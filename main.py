import pennylane as qml
import torch
import torch.nn as nn
from pennylane import numpy as np
import torch.nn.functional as F
import math
import joblib # We import it but will comment out the failing line
import time

# --- Step 1: Define the Quantum Device ---
# We'll use 4 qubits for this example
N_QUBITS = 4
dev = qml.device("default.qubit", wires=N_QUBITS)

# --- Step 2: Define the Quantum Feed-Forward (QFF) Layer ---
# This is a quantum circuit that will replace the classical FFN

@qml.qnode(dev, interface="torch", diff_method="parameter-shift")
def qnode(inputs, weights):
    """
    Quantum circuit that acts as a feed-forward layer.
    
    Args:
        inputs (torch.Tensor): Input tensor of shape (N_QUBITS,).
        weights (torch.Tensor): Weight tensor of shape (n_layers, N_QUBITS, 3).
    """
    # 1. Encode input data
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    
    # 2. Apply trainable quantum layers
    # The template handles the looping over n_layers internally
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
        
    # 3. Return expectation values (measurements)
    # This maps the quantum state back to a classical vector of size N_QUBITS
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

class QuantumFeedForward(nn.Module):
    """
    A quantum feed-forward layer that integrates the QNode into PyTorch.
    """
    def __init__(self, d_model, n_qubits, n_q_layers=1):
        """
        Args:
            d_model (int): Input and output dimension (embedding size).
            n_qubits (int): Number of qubits in the quantum circuit.
            n_q_layers (int): Number of entangling layers in the circuit.
        """
        super().__init__()
        
        # We need classical linear layers to map d_model to n_qubits and back
        self.clayer_in = nn.Linear(d_model, n_qubits)
        
        # Define the weight shapes for the quantum circuit
        # Shape is (n_layers, n_wires, 3 parameters per gate)
        weight_shapes = {"weights": (n_q_layers, n_qubits, 3)}
        
        # Create the TorchLayer
        self.qlayer = qml.qnn.TorchLayer(qnode, weight_shapes)
        
        self.clayer_out = nn.Linear(n_qubits, d_model)
        
    def forward(self, x):
        """
        Forward pass:
        Classical (d_model -> n_qubits) -> Quantum (n_qubits -> n_qubits) -> Classical (n_qubits -> d_model)
        """
        x = self.clayer_in(x)        # (batch_size, seq_len, n_qubits)
        
        # Apply the quantum layer to every token in the sequence
        # We must use .apply() for nn.Module's .to() and .train() to work
        q_out = []
        for i in range(x.size(0)): # Iterate over batch
            q_batch_out = []
            for j in range(x.size(1)): # Iterate over sequence
                q_batch_out.append(self.qlayer(x[i, j]))
            q_out.append(torch.stack(q_batch_out))
        
        x = torch.stack(q_out)      # (batch_size, seq_len, n_qubits)
        
        x = self.clayer_out(x)      # (batch_size, seq_len, d_model)
        return x

# --- Step 3: Define the (Causal) Multi-Head Self-Attention Layer ---
# This is a standard PyTorch implementation
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        # Output projection
        self.c_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (d_model)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.d_model, dim=2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) # (B, nh, T, hs)

        # Causal (Masked) self-attention
        # (B, nh, T, hs) @ (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # --- Causal Mask ---
        # This creates the "look-ahead" mask
        # The mask is a lower-triangular matrix
        mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
        if next(self.parameters()).is_cuda: # Check if model is on GPU
             mask = mask.cuda()
        att = att.masked_fill(mask == 0, float('-inf'))
        # ---------------------
        
        att = F.softmax(att, dim=-1)
        y = att @ v # (B, nh, T, T) @ (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side-by-side

        # output projection
        y = self.c_proj(y)
        return y

# --- Step 4: Define the Transformer Block ---
# This combines Attention and our QFF layer, just like your diagram
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_qubits, n_q_layers):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.qff = QuantumFeedForward(d_model, n_qubits, n_q_layers) # Using our QFF

    def forward(self, x):
        # Residual connections (the "+" symbol in your diagram)
        x = x + self.attn(self.ln1(x))
        x = x + self.qff(self.ln2(x))
        return x

# --- Step 5: Define the full Hybrid Transformer Decoder ---
class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, maxlen):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(maxlen, d_model)

    def forward(self, x):
        B, T = x.size()
        # Get token embeddings
        tok_emb = self.token_emb(x) # (B, T, C)
        # Get positional embeddings
        # .arange(T) creates positions [0, 1, 2, ..., T-1]
        pos = torch.arange(0, T, dtype=torch.long, device=x.device).unsqueeze(0) # (1, T)
        pos_emb = self.pos_emb(pos) # (1, T, C)
        # Add them together (via broadcasting)
        return tok_emb + pos_emb

class HybridTransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, maxlen, n_heads, n_qubits, n_q_layers, num_blocks):
        super().__init__()
        self.token_pos_embedding = TokenAndPositionEmbedding(vocab_size, d_model, maxlen)
        
        # Stack of Transformer Blocks ("8x" in your diagram)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, n_qubits, n_q_layers)
            for _ in range(num_blocks)
        ])
        
        self.ln_f = nn.LayerNorm(d_model) # Final LayerNorm
        self.lm_head = nn.Linear(d_model, vocab_size) # Final linear layer to get logits

    def forward(self, idx):
        B, T = idx.size()
        
        # 1. Get Token & Position Embeddings
        x = self.token_pos_embedding(idx) # (B, T, C)
        
        # 2. Pass through all Transformer Blocks
        for block in self.transformer_blocks:
            x = block(x) # (B, T, C)
            
        # 3. Final LayerNorm
        x = self.ln_f(x) # (B, T, C)
        
        # 4. Final Linear layer (logits)
        logits = self.lm_head(x) # (B, T, vocab_size)
        
        return logits

# --- Step 6: Tokenizer, Data Prep, and Model Instantiation ---

# 6a. Simple Character-Level Tokenizer
class SimpleTokenizer:
    def __init__(self, data, special_tokens=None):
        self.PAD_TOKEN = "<PAD>"
        self.START_TOKEN = "<START>"
        self.END_TOKEN = "<END>"
        
        if special_tokens is None:
            special_tokens = [self.PAD_TOKEN, self.START_TOKEN, self.END_TOKEN]
            
        chars = sorted(list(set("".join(data))))
        self.vocab = special_tokens + chars
        
        self.char_to_idx = {ch: i for i, ch in enumerate(self.vocab)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.vocab)}
        
        self.vocab_size = len(self.vocab)
        self.pad_id = self.char_to_idx[self.PAD_TOKEN]
        self.start_id = self.char_to_idx[self.START_TOKEN]
        self.end_id = self.char_to_idx[self.END_TOKEN]

    def encode(self, s):
        return [self.start_id] + [self.char_to_idx.get(c, self.pad_id) for c in s] + [self.end_id]

    def decode(self, ids):
        return "".join([self.idx_to_char.get(i, "?") for i in ids if i not in [self.start_id, self.end_id, self.pad_id]])

    def pad(self, tokens, maxlen):
        if len(tokens) >= maxlen:
            return tokens[:maxlen]
        return tokens + [self.pad_id] * (maxlen - len(tokens))

# 6b. Dummy SMILES data
dummy_smiles_data = [
    "CCO",       # Ethanol
    "C(=O)O",    # Formic Acid
    "CC(=O)Oc1ccccc1C(=O)O", # Aspirin (simplified)
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", # Caffeine
    "CC(C)CN"     # Isobutylamine
]

# 6c. Tokenize and pad the data
# Find the longest SMILES string to set MAXLEN automatically
maxlen_auto = max(len(s) for s in dummy_smiles_data) + 2 # +2 for <START> and <END>
MAXLEN = 30 # Or set manually, e.g., 30
print(f"Max sequence length (MAXLEN): {MAXLEN}")

tokenizer = SimpleTokenizer(dummy_smiles_data)
tokenized_data = [tokenizer.pad(tokenizer.encode(s), MAXLEN) for s in dummy_smiles_data]
data_tensor = torch.tensor(tokenized_data, dtype=torch.long)

print(f"Tokenized data shape: {data_tensor.shape}")
print(f"Vocabulary size: {tokenizer.vocab_size}")

VOCAB_SIZE = tokenizer.vocab_size
PAD_ID = tokenizer.pad_id

# 6d. Create Model Hyperparameters
D_MODEL = 32         # Embedding dimension (must be divisible by N_HEADS)
N_HEADS = 4          # Number of attention heads
N_QUBITS = N_QUBITS  # 4, from Step 1
N_Q_LAYERS = 2       # Number of quantum entangling layers
NUM_BLOCKS = 3       # Number of Transformer blocks (e.g., the "8x" in diagram)
LEARNING_RATE = 1e-3
EPOCHS = 10

# 6e. Instantiate the model
model = HybridTransformerDecoder(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    maxlen=MAXLEN,
    n_heads=N_HEADS,
    n_qubits=N_QUBITS,
    n_q_layers=N_Q_LAYERS,
    num_blocks=NUM_BLOCKS
)

# 6f. Count and print parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\nModel instantiated.")
print(f"Total trainable parameters: {count_parameters(model):,}")


# --- Step 7: Training Loop (PyTorch) ---
print("\n--- Starting Model Training (PyTorch) ---")

# Prepare inputs (x) and targets (y)
# x = all tokens EXCEPT the last one
x_train = data_tensor[:, :-1]
# y = all tokens EXCEPT the first one
y_train = data_tensor[:, 1:]

print(f"Original data shape: {data_tensor.shape}")
print(f"x_train shape (inputs): {x_train.shape}")
print(f"y_train shape (targets): {y_train.shape}")


# Standard PyTorch setup
# We use ignore_index=PAD_ID so padding doesn't contribute to the loss
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

model.train() # Set model to training mode

start_time = time.time()
for epoch in range(EPOCHS):
    # --- Forward pass ---
    # outputs (logits) will have shape (batch, seq_len, vocab_size)
    outputs = model(x_train)
    
    # --- Calculate loss ---
    # We must flatten the logits and targets for CrossEntropyLoss
    # Logits: (B, T, V) -> (B*T, V)
    # Target: (B, T) -> (B*T)
    # This .reshape() is safer than .view()
    loss = loss_fn(outputs.reshape(-1, VOCAB_SIZE), y_train.reshape(-1))
    
    # --- Backward pass and optimization ---
    optimizer.zero_grad() # Clear old gradients
    loss.backward()       # Compute new gradients
    optimizer.step()      # Update model parameters
    
    if (epoch + 1) % (EPOCHS // 10 or 1) == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.4f}")

end_time = time.time()
print(f"--- Training finished in {end_time - start_time:.2f}s ---")


# --- Step 8: Save the Model (PyTorch way) ---
print("\n--- Saving Model ---")

# This is the *recommended* way to save PyTorch models.
# It saves only the learned weights (the "state dictionary").
model_path = "hybrid_transformer_state.pth"
torch.save(model.state_dict(), model_path)
print(f"Model state dictionary saved to {model_path}")

# This is the joblib/pickle method you asked for.
# It often fails with complex models, qnodes, or lambda functions.
# We will leave it commented out as it caused the error.
# try:
#     joblib.dump(model, "hybrid_transformer.joblib")
#     print("Full model saved with joblib (can be brittle).")
# except Exception as e:
#     print(f"Could not save with joblib (this is common): {e}")


# --- Step 9: Inference (SMILES Generation) ---
print("\n--- Starting Inference ---")

model.eval() # Set model to evaluation mode (disables dropout, etc.)

# We'll start the sequence with the <START> token
start_token = tokenizer.start_id
generated_sequence = [start_token]

# Create the initial input tensor
# We use torch.long for token IDs
input_tensor = torch.tensor([generated_sequence], dtype=torch.long)

print(f"Generating SMILES starting with '<START>'...")

with torch.no_grad(): # Disable gradient calculation for efficiency
    for _ in range(MAXLEN - 1): # Generate up to MAXLEN tokens
        
        # --- Get Logits ---
        # Pass the current sequence through the model
        # The input_tensor will grow: [1, 1], then [1, 2], [1, 3], ...
        logits = model(input_tensor) # Shape: (1, current_seq_len, vocab_size)
        
        # --- Get Next Token ---
        # We only care about the *last* token's prediction
        last_token_logits = logits[0, -1, :] # Shape: (vocab_size,)
        
        # Apply softmax to get probabilities
        probs = F.softmax(last_token_logits, dim=0)
        
        # Sample from the distribution
        next_token = torch.multinomial(probs, num_samples=1).item()
        
        # --- Stop Condition ---
        # If we generate the <END> token, we're done
        if next_token == tokenizer.end_id:
            break
            
        # --- Append and Continue ---
        # Add the new token to our sequence
        generated_sequence.append(next_token)
        
        # Update the input_tensor for the next loop iteration
        input_tensor = torch.tensor([generated_sequence], dtype=torch.long)

# Decode the generated sequence of IDs back into a string
generated_smiles = tokenizer.decode(generated_sequence)

print(f"\nGenerated token IDs: {generated_sequence}")
print(f"Generated SMILES: {generated_smiles}")

