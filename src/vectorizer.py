"""
Vectorizer Module - Convert sentences to numerical vectors using Word2Vec
Uses pre-trained model or creates lightweight mock for testing
"""

from typing import List
import numpy as np


class SentenceVectorizer:
    """Converts text sentences to numerical vectors using Word2Vec."""
    
    def __init__(self, vector_size: int = 100):
        """
        Initialize vectorizer with Word2Vec model.
        
        Args:
            vector_size: Dimension of word vectors (default 100)
        """
        self.vector_size = vector_size
        self.model = None
        self.use_mock = False
        
        print("\n[*] Loading Word2Vec model...")
        try:
            # Try to load pre-trained Word2Vec model
            import gensim.downloader as api
            # Using smaller model for faster loading (50D vectors)
            self.model = api.load('glove-wiki-gigaword-50')
            self.vector_size = 50
            print("[OK] Loaded pre-trained GloVe model (50 dimensions)\n")
        except Exception as e:
            print(f"[WARNING] Could not load pre-trained model: {e}")
            print("[OK] Using lightweight mock Word2Vec (100 dimensions)\n")
            self.use_mock = True
            self._create_mock_model()
    
    def _create_mock_model(self):
        """Create a simple mock Word2Vec for testing without downloads."""
        # Create consistent random vectors for common words
        np.random.seed(42)
        
        # Common words that appear in our templates
        common_words = [
            'i', 'the', 'is', 'am', 'are', 'this', 'that', 'and', 'or',
            'love', 'hate', 'feel', 'very', 'today', 'day', 'life',
            'happy', 'sad', 'angry', 'wonderful', 'terrible', 'great',
            'dog', 'cat', 'animal', 'car', 'truck', 'vehicle',
            'computer', 'software', 'technology', 'sun', 'rain', 'snow',
            'weather', 'sports', 'reading', 'cooking', 'book', 'food'
        ]
        
        # Create random but consistent vectors
        self.mock_vectors = {}
        for word in common_words:
            self.mock_vectors[word] = np.random.randn(self.vector_size)
        
        # Mean vector for unknown words
        self.mean_vector = np.zeros(self.vector_size)
    
    def _get_word_vector(self, word: str) -> np.ndarray:
        """
        Get vector for a single word.
        
        Args:
            word: Word to vectorize
            
        Returns:
            Vector representation of the word
        """
        word = word.lower()
        
        if self.use_mock:
            # Use mock vectors
            return self.mock_vectors.get(word, self.mean_vector)
        else:
            # Use real Word2Vec model
            try:
                return self.model[word]
            except KeyError:
                # Return zero vector for unknown words
                return np.zeros(self.vector_size)
    
    def sentence_to_vector(self, sentence: str) -> np.ndarray:
        """
        Convert a sentence to a vector by averaging word vectors.
        
        Args:
            sentence: Input sentence
            
        Returns:
            Vector representation of sentence (average of word vectors)
        """
        # Tokenize: split by spaces and remove punctuation
        words = sentence.lower().replace(',', '').replace('.', '').split()
        
        if len(words) == 0:
            return np.zeros(self.vector_size)
        
        # Get vectors for all words (vectorized operation)
        word_vectors = np.array([self._get_word_vector(word) for word in words])
        
        # Average all word vectors to get sentence vector
        sentence_vector = np.mean(word_vectors, axis=0)
        
        return sentence_vector
    
    def vectorize_sentences(self, sentences: List[str]) -> np.ndarray:
        """
        Convert multiple sentences to vectors (batch processing).
        
        Args:
            sentences: List of sentences
            
        Returns:
            Array of shape (n_sentences, vector_size)
        """
        # Vectorize each sentence
        vectors = np.array([self.sentence_to_vector(s) for s in sentences])
        
        return vectors


def load_vectorizer() -> SentenceVectorizer:
    """
    Create and return a sentence vectorizer instance.
    
    Returns:
        Initialized SentenceVectorizer
    """
    return SentenceVectorizer()