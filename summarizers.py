from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer

from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.summarizers.sum_basic import SumBasicSummarizer
from sumy.summarizers.kl import KLSummarizer

from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words


LANGUAGE = "english"


def summarize_text(text, method, sentence_count=3):

    parser = PlaintextParser.from_string(
        text,
        Tokenizer(LANGUAGE)
    )

    stemmer = Stemmer(LANGUAGE)

    summarizers = {
        "TextRank": TextRankSummarizer(stemmer),
        "LSA": LsaSummarizer(stemmer),
        "LexRank": LexRankSummarizer(stemmer),
        "Luhn": LuhnSummarizer(stemmer),
        "SumBasic": SumBasicSummarizer(stemmer),
        "KL-Sum": KLSummarizer(stemmer)
    }

    summarizer = summarizers[method]

    summarizer.stop_words = get_stop_words(LANGUAGE)

    summary = summarizer(
        parser.document,
        sentence_count
    )

    return " ".join(str(sentence) for sentence in summary)