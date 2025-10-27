import pandas as pd 
from keras.models import Model, Sequential
from keras.layers import LSTM, BatchNormalization, Embedding, Dense, TextVectorization
import numpy as np
import tensorflow as tf

data = pd.DataFrame(pd.read_csv("/home/nandhan/Research/Experiment/Data/DNA_Sequnce/train.csv"))
datay = data['NucleotideSequence']
datain = data['Description']

data['cleaned_seq'] = datay.str.strip('<>')
data['_target'] = data['cleaned_seq'].apply(lambda x : ' '.join(list(x)))

data['final_target_sequnce'] = '<START>' + data['_target'] + '<END>'
target_texts = data['final_target_sequnce'].to_list()

max_target_len = max(len(s.split()) for s in target_texts)

vectorLayer = TextVectorization(
    output_mode='int',
    split='whitespace',
    output_sequence_length=max_target_len
)
target_input_texts = datain.tolist()
max_input_tokens = max(len(s.split()) for s in target_input_texts)
vectorLayer.adapt(target_texts)


input_vectoriser = TextVectorization(
    output_mode='int',
    max_tokens=2000,
    output_sequence_length=max_input_tokens
)
input_vectoriser.adapt(target_input_texts)
vocab = vectorLayer.get_vocabulary()

input_data_encoder = input_vectoriser(np.array(target_input_texts))
output_data_decoder = vectorLayer(np.array(target_texts))
decoder_output_input = output_data_decoder[:, :-1]
decoder_target_data  = output_data_decoder[:, 1:]
decoder_target_data_one_hot = tf.one_hot(decoder_target_data, depth=vectorLayer.vocabulary_size())

print(decoder_target_data_one_hot)
#print(data['final_target_sequnce'].head())

class AlphaV2DNA(Model):
    def __init__(self, latent_dim, input_vectoriser, target_vectoriser):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_vectoriser = input_vectoriser
        self.target_vectoriser = target_vectoriser

        self.target_vocab = self.target_vectoriser.get_vocabulary()
        self.input_vocab_size = self.input_vectoriser.vocabulary_size()
        self.target_vocab_size = self.target_vectoriser.vocabulary_size()
        self.index_to_chars = {i: char for i, char in enumerate(self.target_vocab)}

        self.encoder_embedding_layer = Embedding(self.input_vocab_size, latent_dim, mask_zero=True, name="enc_embedding")
        self.encoder_lstm_1 = LSTM(latent_dim, return_sequences=True, name="encoder_lstm")
        self.encoder_lstm_2 = LSTM(latent_dim, return_state=True, name="encoder_lstm_2")


        self.decoder_embedding_layer = Embedding(self.target_vocab_size, latent_dim, mask_zero=True, name="dec_embedding")
        self.decoder_lstm_1 = LSTM(latent_dim, return_sequences=True, name='decoder_lstm')
        self.decoder_lstm_2 = LSTM(latent_dim, return_sequences=True, return_state=True, name='decoder_lstm_2')
        self.super_dense = Dense(self.target_vocab_size, activation='relu', name='dense2')
        self.decoder_dense = Dense(self.target_vocab_size, activation='softmax', name='decoder_dense')
        self.BatchNorm = BatchNormalization(name="sublayer")

    def call(self, inputs):
     encoder_inputs, decoder_inputs = inputs
     enc_emb = self.encoder_embedding_layer(encoder_inputs)
     encoder_outputs_1 = self.encoder_lstm_1(enc_emb)
     _, state_h, state_c = self.encoder_lstm_2(encoder_outputs_1)
     encoder_states = [state_h, state_c]
     dec_emb = self.decoder_embedding_layer(decoder_inputs)
    
     decoder_outputs_1 = self.decoder_lstm_1(dec_emb, initial_state=encoder_states)
     decoder_outputs_2, _, _ = self.decoder_lstm_2(decoder_outputs_1)
    
     final_outputs = self.BatchNorm(decoder_outputs_2)
     final_outputs = self.decoder_dense(final_outputs)
    
     return final_outputs

    def predict_sequence(self, input_text):
        """Defines the step-by-step logic for INFERENCE."""
        # Vectorize the input text
        input_seq = self.input_vectorizer([input_text])

        # Get the context vector from the encoder
        enc_emb = self.encoder_embedding(input_seq)
        _, state_h, state_c = self.encoder_lstm(enc_emb)
        states_value = [state_h, state_c]

        # Start the decoding with the '<start>' token
        start_token_index = self.target_vectorizer.get_vocabulary().index('<START>')
        target_seq = np.array([[start_token_index]])

        stop_condition = False
        decoded_sequence = ""

        while not stop_condition:
            dec_emb = self.decoder_embedding_layer(target_seq)
            output_tokens, h, c = self.decoder_lstm(dec_emb, initial_state=states_value)
            output_tokens = self.decoder_dense(output_tokens)

            sampled_token_index = np.argmax(output_tokens[0, -1, :])
            sampled_char = self.index_to_char.get(sampled_token_index, '')

            
            if sampled_char == '<END>' or len(decoded_sequence) > max_target_len * 2:
                stop_condition = True
            else:
                decoded_sequence += sampled_char

            target_seq = np.array([[sampled_token_index]])
            states_value = [h, c]

        return f"<{decoded_sequence}>"


latent_dim = 256
model = AlphaV2DNA(latent_dim, input_vectoriser, vectorLayer)
encoder_input_data = input_vectoriser(np.array(target_input_texts))
decoder_input_data = decoder_output_input
model.compile(optimizer="rmsprop", loss="categorical_crossentropy", metrics=["accuracy"])


print("\nStarting model training...")

model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data_one_hot,
    batch_size=2,
    epochs=2,
    validation_split=0.2,
    verbose=1
)
print("Training finished.")
model.save('AlphaV2DNA.keras')





