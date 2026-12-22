import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Define our training data
# For a real research project, this would be a large CSV file. 
# Here, we hardcode examples so you can see exactly how the ML model learns.
TRAINING_DATA = [
    # Coding Intent
    ("Write a python script to scrape a website", "coding"),
    ("How do I fix a null pointer exception in Java?", "coding"),
    ("Create a React component for a login form", "coding"),
    ("Explain how bubble sort works with C++ code", "coding"),
    ("Debug this SQL query for me", "coding"),
    
    # Creative Writing Intent
    ("Write a sci-fi story about a time traveler", "creative_writing"),
    ("Give me 5 name ideas for a fantasy tavern", "creative_writing"),
    ("Compose a poem about the ocean", "creative_writing"),
    ("Write a script for a short romantic comedy scene", "creative_writing"),
    
    # Summarization Intent
    ("Summarize this article into 3 bullet points", "summarization"),
    ("Give me the tl;dr of the theory of relativity", "summarization"),
    ("Condense this text block into one sentence", "summarization"),
    ("What is the main takeaway from this document?", "summarization"),
    
    # General QA / Analysis Intent
    ("What is the capital of France?", "general"),
    ("Who won the world cup in 2022?", "general"),
    ("Explain the difference between a stock and a bond", "general"),
    ("How many planets are in the solar system?", "general"),
    ("Translate this sentence to Spanish", "general")
]

MODEL_PATH = "model_cache.pkl"

class IntentClassifier:
    def __init__(self):
        self.model = None
        self._load_or_train_model()

    def _load_or_train_model(self):
        """
        Loads the AI model if it exists, otherwise trains a new one from scratch.
        """
        # If we already trained it, load it to save time (good for the web app)
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                self.model = pickle.load(f)
        else:
            self._train_new_model()

    def _train_new_model(self):
        """
        Trains the Naive Bayes model using TF-IDF text vectorization.
        """
        # Split our hardcoded training data into Inputs (X) and Labels (y)
        X = [item[0] for item in TRAINING_DATA]
        y = [item[1] for item in TRAINING_DATA]

        # Pipeline: 
        # 1. TfidfVectorizer turns words into numbers (word frequencies).
        # 2. MultinomialNB is the actual classification algorithm.
        self.model = make_pipeline(TfidfVectorizer(), MultinomialNB())
        
        # Train the model!
        self.model.fit(X, y)
        print("Model trained successfully.")

        # Save to disk
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(self.model, f)

    def predict_intent(self, prompt: str) -> str:
        """
        Takes a new, unseen prompt and predicts its intent.
        """
        # The model returns a list of predictions. We just want the first one.
        prediction = self.model.predict([prompt])
        return prediction[0]

# --- Testing Section ---
# If you run just this file directly in the terminal, it will run the code below.
# If another file imports this file, the code below is ignored.
if __name__ == "__main__":
    classifier = IntentClassifier()
    
    # Let's test it with completely new phrases it has never seen before!
    test_prompts = [
        "Can you build a Node.js REST API with Express?",
        "Tell me a bedtime story about a brave knight.",
        "What are the key points of the Magna Carta?",
        "How tall is Mount Everest?"
    ]
    
    print("\n--- Testing the Intent Classifier ---")
    for prompt in test_prompts:
        intent = classifier.predict_intent(prompt)
        print(f"Prompt: '{prompt}'\nPredicted Intent: -> {intent.upper()}\n")
