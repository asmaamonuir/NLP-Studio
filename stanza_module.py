import stanza
import pandas as pd

nlp = stanza.Pipeline(
    lang="en",
    processors="tokenize,pos,lemma,ner,depparse",
    verbose=False
)

def analyze_stanza(text):

    doc = nlp(text)

    tokens = []
    pos = []
    dependencies = []

    for sentence in doc.sentences:

        for word in sentence.words:

            tokens.append(word.text)

            pos.append({
                "Word": word.text,
                "POS": word.upos,
                "XPOS": word.xpos,
                "Lemma": word.lemma
            })

            dependencies.append({
                "Word": word.text,
                "Head": word.head,
                "Dependency": word.deprel
            })

    entities = []

    for entity in doc.ents:
        entities.append({
            "Entity": entity.text,
            "Label": entity.type
        })

    return {
        "tokens": tokens,
        "pos": pd.DataFrame(pos),
        "entities": pd.DataFrame(entities),
        "dependencies": pd.DataFrame(dependencies)
    }