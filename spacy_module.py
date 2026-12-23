import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm")


def analyze_spacy(text):

    doc = nlp(text)

    tokens = [token.text for token in doc]

    pos = [
        {
            "Word": token.text,
            "POS": token.pos_,
            "Tag": token.tag_
        }
        for token in doc
    ]

    entities = [
        {
            "Entity": ent.text,
            "Label": ent.label_
        }
        for ent in doc.ents
    ]

    lemmas = [
        {
            "Word": token.text,
            "Lemma": token.lemma_
        }
        for token in doc
    ]

    return {
        "tokens": tokens,
        "pos": pd.DataFrame(pos),
        "entities": pd.DataFrame(entities),
        "lemmas": pd.DataFrame(lemmas)
    }