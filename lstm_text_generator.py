
import tensorflow as tf
import numpy as np
import os
import time
import requests
import string

# Physical devices check (optional, good for debugging)
print("TensorFlow Version:", tf.__version__)

class LSTMTextGenerator:
    def __init__(self, seq_length=100, batch_size=64, buffer_size=10000, embedding_dim=256, rnn_units=1024):
        self.seq_length = seq_length
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.embedding_dim = embedding_dim
        self.rnn_units = rnn_units
        self.model = None
        self.chars = None
        self.char2idx = None
        self.idx2char = None
        self.vocab_size = None

    def download_dataset(self, url="https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt", save_path="shakespeare.txt"):
        """Downloads the dataset if it doesn't exist."""
        if not os.path.exists(save_path):
            print(f"Downloading dataset from {url}...")
            response = requests.get(url)
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print("Download complete.")
        else:
            print("Dataset already exists.")
        return save_path

    def preprocess_text(self, text_path):
        """Reads, lowercases, and removes punctuation from text."""
        print("Preprocessing text...")
        with open(text_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Instruction: Convert to lowercase
        text = text.lower()

        # Instruction: Remove punctuation
        # Create a translation table that maps each punctuation character to None
        translator = str.maketrans('', '', string.punctuation)
        text = text.translate(translator)
        
        # We might want to keep newlines to preserve structure, 
        # but strict "remove punctuation" might imply removing everything non-alphanumeric.
        # However, for Shakespeare, keeping structure is nice. 
        # Use simple translation for standard punctuation.
        
        print(f"Text length after preprocessing: {len(text)} characters")
        return text

    def create_dataset(self, text):
        """Tokenizes text and creates tf.data.Dataset."""
        print("Creating dataset...")
        # Dictionary to map characters to integers
        self.chars = sorted(list(set(text)))
        self.char2idx = {u: i for i, u in enumerate(self.chars)}
        self.idx2char = np.array(self.chars)
        self.vocab_size = len(self.chars)

        print(f"Unique characters: {self.vocab_size}")

        # Vectorize the text
        text_as_int = np.array([self.char2idx[c] for c in text])

        # Create training examples / targets
        char_dataset = tf.data.Dataset.from_tensor_slices(text_as_int)

        # Create sequences
        sequences = char_dataset.batch(self.seq_length + 1, drop_remainder=True)

        def split_input_target(chunk):
            input_text = chunk[:-1]
            target_text = chunk[1:]
            return input_text, target_text

        dataset = sequences.map(split_input_target)
        
        # Shuffle and batch
        dataset = dataset.shuffle(self.buffer_size).batch(self.batch_size, drop_remainder=True)
        return dataset

    def build_model(self):
        """Builds the LSTM model."""
        print("Building model...")
        self.model = tf.keras.Sequential([
            tf.keras.layers.Embedding(self.vocab_size, self.embedding_dim),
            tf.keras.layers.LSTM(self.rnn_units,
                                 return_sequences=True,
                                 stateful=False,
                                 recurrent_initializer='glorot_uniform'),
            tf.keras.layers.Dense(self.vocab_size)
        ])
        
        # Note: We don't use Softmax activation in the last layer here because
        # we will use from_logits=True in the loss function for numerical stability.
        # This is efficient and standard practice in TF text generation tutorials.

        self.model.compile(optimizer='adam',
                           loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        self.model.summary()

    def train(self, dataset, epochs=10, checkpoint_dir='./training_checkpoints'):
        """Trains the model."""
        print(f"Starting training for {epochs} epochs...")
        checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt_{epoch}.weights.h5")
        
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_prefix,
            save_weights_only=True)
        
        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3)

        history = self.model.fit(dataset, epochs=epochs, callbacks=[checkpoint_callback, early_stopping])
        print("Training complete.")
        return history

    def generate_text(self, start_string, num_generate=1000, temperature=1.0):
        """Generates text from a seed string."""
        print(f"Generating {num_generate} characters starting with '{start_string}'...")
        
        # Apply the same preprocessing to seed
        start_string = start_string.lower()
        translator = str.maketrans('', '', string.punctuation)
        start_string = start_string.translate(translator)

        if not start_string:
             # Fallback if seed is empty or only punctuation
            start_string = "shall i compare thee" 

        input_eval = [self.char2idx[s] for s in start_string if s in self.char2idx]
        if not input_eval:
             print("Error: Seed characters not in vocabulary.")
             return ""
             
        input_eval = tf.expand_dims(input_eval, 0)

        text_generated = []

        # reset states if model is stateful (ours is not stateful in training, 
        # but could be built that way. Here standard stateless generation loop)
        self.model.reset_states()

        for i in range(num_generate):
            predictions = self.model(input_eval)
            # Remove the batch dimension
            predictions = tf.squeeze(predictions, 0)

            # using a categorical distribution to predict the character returned by the model
            predictions = predictions / temperature
            predicted_id = tf.random.categorical(predictions, num_samples=1)[-1,0].numpy()

            # Pass the predicted character as the next input to the model
            # along with the previous hidden state
            input_eval = tf.expand_dims([predicted_id], 0)

            text_generated.append(self.idx2char[predicted_id])

        return (start_string + ''.join(text_generated))

def main():
    generator = LSTMTextGenerator(seq_length=100) # High epochs for better results, user can interrupt
    
    # 1. Loading
    file_path = generator.download_dataset()
    
    # 2. Preprocessing
    text = generator.preprocess_text(file_path)
    
    # 3. Dataset Creation
    dataset = generator.create_dataset(text)
    
    # 4. Model Design
    generator.build_model()
    
    # 5. Training
    # For demonstration purposes in a script, we might want fewer epochs 
    # but the prompt asks for a "good" model. 
    # I'll set a default of 10 in train() or call with fewer for quick testing.
    # Let's try 5 epochs for the run.
    generator.train(dataset, epochs=5) 
    
    # 6. Generation
    seed = "To be or not to be"
    generated_text = generator.generate_text(seed)
    
    print("\n--- GENERATED TEXT ---\n")
    print(generated_text)
    print("\n----------------------\n")

if __name__ == "__main__":
    main()
