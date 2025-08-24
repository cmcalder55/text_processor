from preprocessing import tokenizer # , text_features
from sklearn.feature_extraction.text import TfidfVectorizer

# TODO
class TextProcessor:
    def __init__(self, 
                 tokenizer: tokenizer.Tokenizer=tokenizer.Tokenizer(),
                 tfidf_vectorizer: TfidfVectorizer=TfidfVectorizer(),
                 bert_vectorizer=None,
                 bow_vectorizer=None,
                 w2v_vectorizer=None
            ):
        # tokenizer
        self.tokenizer = tokenizer
        self.tokenized = None
        self.vocabulary = None
        # feature representation
        self.tf_idf = None
        self.dtm = None
        # vectorizers
        self.vectorizers = {
            "tfidf": tfidf_vectorizer,
            "bert": bert_vectorizer,
            "bow": bow_vectorizer,
            "w2v": w2v_vectorizer
        }
        
    