import pandas as pd
import numpy as np
import tensorflow as tf
from keras.models import Model, load_model
from keras.layers import LSTM, BatchNormalization, Embedding, Dense, TextVectorization

# --- 1. Re-define the Custom Model Class ---
# Keras needs the original class definition to reconstruct the model.
# This must be an EXACT copy of the class used for training.
class AlphaV2DNA(Model):
    def __init__(self, latent_dim, input_vectoriser, target_vectoriser):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_vectoriser = input_vectoriser
        self.target_vectoriser = target_vectoriser

        self.target_vocab = self.target_vectoriser.get_vocabulary()
        self.input_vocab_size = self.input_vectoriser.vocabulary_size()
        self.target_vocab_size = self.target_vectoriser.vocabulary_size()
        self.index_to_char = {i: char for i, char in enumerate(self.target_vocab)}
        self.max_target_len = self.target_vectoriser.get_config()['output_sequence_length']

        # --- Layer Definitions ---
        self.encoder_embedding_layer = Embedding(self.input_vocab_size, latent_dim, mask_zero=True, name="enc_embedding")
        self.encoder_lstm_1 = LSTM(latent_dim, return_sequences=True, name="encoder_lstm_1")
        self.encoder_lstm_2 = LSTM(latent_dim, return_state=True, name="encoder_lstm_2")

        self.decoder_embedding_layer = Embedding(self.target_vocab_size, latent_dim, mask_zero=True, name="dec_embedding")
        self.decoder_lstm_1 = LSTM(latent_dim, return_sequences=True, return_state=True, name='decoder_lstm_1')
        self.decoder_lstm_2 = LSTM(latent_dim, return_sequences=True, return_state=True, name='decoder_lstm_2')

        self.BatchNorm = BatchNormalization(name="batch_norm_layer")
        self.super_dense = Dense(self.target_vocab_size, activation='relu', name='super_dense_relu')
        self.decoder_dense = Dense(self.target_vocab_size, activation='softmax', name='final_output_dense')

    # The 'call' method is not used for inference, but is required for model loading.
    def call(self, inputs):
        # This defines the training forward pass, which Keras uses to rebuild the model graph.
        encoder_inputs, decoder_inputs = inputs
        enc_emb = self.encoder_embedding_layer(encoder_inputs)
        encoder_outputs_1 = self.encoder_lstm_1(enc_emb)
        _, state_h, state_c = self.encoder_lstm_2(encoder_outputs_1)
        encoder_states = [state_h, state_c]
        dec_emb = self.decoder_embedding_layer(decoder_inputs)
        decoder_outputs_1, _, _ = self.decoder_lstm_1(dec_emb, initial_state=encoder_states)
        decoder_outputs_2, _, _ = self.decoder_lstm_2(decoder_outputs_1)
        normalized_outputs = self.BatchNorm(decoder_outputs_2)
        intermediate_outputs = self.super_dense(normalized_outputs)
        final_outputs = self.decoder_dense(intermediate_outputs)
        return final_outputs

    def predict_sequence(self, input_text):
        """Defines the step-by-step logic for INFERENCE (Testing)."""
        input_seq = self.input_vectoriser([input_text])
        enc_emb = self.encoder_embedding_layer(input_seq)
        encoder_outputs_1 = self.encoder_lstm_1(enc_emb)
        _, state_h, state_c = self.encoder_lstm_2(encoder_outputs_1)
        
        decoder_states_1 = [state_h, state_c]
        decoder_states_2 = [tf.zeros((1, self.latent_dim)), tf.zeros((1, self.latent_dim))]

        start_token_index = self.target_vectoriser.get_vocabulary().index('<START>')
        target_seq = tf.constant([[start_token_index]])

        decoded_sequence = ""
        for _ in range(self.max_target_len):
            dec_emb = self.decoder_embedding_layer(target_seq)
            dec_out_1, h1, c1 = self.decoder_lstm_1(dec_emb, initial_state=decoder_states_1)
            dec_out_2, h2, c2 = self.decoder_lstm_2(dec_out_1, initial_state=decoder_states_2)
            
            normalized = self.BatchNorm(dec_out_2)
            intermediate = self.super_dense(normalized)
            final_outputs = self.decoder_dense(intermediate)
            
            sampled_token_index = tf.argmax(final_outputs[0, -1, :]).numpy()
            sampled_char = self.index_to_char.get(sampled_token_index, '')

            if sampled_char == '<END>': break
            decoded_sequence += sampled_char
            
            target_seq = tf.constant([[sampled_token_index]])
            decoder_states_1, decoder_states_2 = [h1, c1], [h2, c2]

        return f"<{decoded_sequence}>"

# --- Main Prediction Script ---
def perform_predictions():
    # --- 2. Recreate and Adapt Vectorizers from Training Data ---
    # The model was trained with specific word-to-integer mappings. We must recreate
    # these exact mappings by adapting the vectorizers on the original training data.
    print("Re-adapting vectorizers on train.csv to ensure correct vocabulary...")
    try:
        train_df = pd.read_csv("train.csv")
    except FileNotFoundError:
        print("Error: train.csv not found. It's needed to build the vocabulary.")
        return

    input_texts_train = train_df['Description'].tolist()
    
    def preprocess_target_sequence(seq):
        cleaned = str(seq).strip('<>')
        spaced = ' '.join(list(cleaned))
        return '<START> ' + spaced + ' <END>'
    
    target_texts_train = train_df['NucleotideSequence'].apply(preprocess_target_sequence).tolist()

    max_input_len = max(len(s.split()) for s in input_texts_train)
    max_target_len = max(len(s.split()) for s in target_texts_train)

    input_vectoriser = TextVectorization(max_tokens=2000, output_sequence_length=max_input_len)
    target_vectoriser = TextVectorization(split='whitespace', output_sequence_length=max_target_len)

    input_vectoriser.adapt(input_texts_train)
    target_vectoriser.adapt(target_texts_train)
    print("Vectorizers are ready.")

    # --- 3. Load the Saved Model ---
    model_path = 'AlphaV2DNA.keras'
    print(f"\nLoading trained model from {model_path}...")
    try:
        # Crucial: Pass the custom class to custom_objects for loading
        loaded_model = load_model(
            model_path, 
            custom_objects={'AlphaV2DNA': AlphaV2DNA}
        )
        # Manually set the vectorizers on the loaded model instance
        loaded_model.input_vectoriser = input_vectoriser
        loaded_model.target_vectoriser = target_vectoriser
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # --- 4. Load Test Data and Perform Predictions ---
    print("\n--- Running Predictions on test.csv ---")
    try:
        test_df = pd.read_csv('test.csv')
    except FileNotFoundError:
        print("Error: test.csv not found. Cannot perform prediction.")
        return

    for index, row in test_df.iterrows():
        input_text = row['Description']
        actual_sequence = row['NucleotideSequence']
        
        # Use the loaded model's prediction method
        predicted_sequence = loaded_model.predict_sequence(input_text)

        print(f"Input:     {input_text}")
        print(f"Predicted: {predicted_sequence}")
        print(f"Actual:    {actual_sequence}\n")

if __name__ == "__main__":
    perform_predictions()