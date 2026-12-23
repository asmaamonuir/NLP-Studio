import streamlit as st
from spacy_module import analyze_spacy
from stanza_module import analyze_stanza
from summarizers import summarize_text

st.set_page_config(
    page_title="NLP Studio",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 NLP Studio")
st.subheader("Natural Language Processing & Text Summarization")

st.write(
    "Analyze text using spaCy and Stanza, "
    "or summarize it using different NLP algorithms."
)

st.divider()

text_input = st.text_area(
    "Enter your text here:",
    height=220,
    placeholder="Paste your English text here..."
)

tool = st.selectbox(
    "Choose a tool:",
    [
        "spaCy Analysis",
        "Stanza Analysis",
        "Text Summarization"
    ]
)

if tool == "Text Summarization":
    method = st.selectbox(
        "Choose Summarization Method:",
        [
            "TextRank",
            "LSA",
            "LexRank",
            "Luhn",
            "SumBasic",
            "KL-Sum"
        ]
    )

    sentence_count = st.slider(
        "Number of summary sentences:",
        min_value=1,
        max_value=10,
        value=3
    )

if st.button("Run Analysis", type="primary"):

    if not text_input.strip():
        st.warning("Please enter some text first.")

    else:
        with st.spinner("Processing..."):

            try:
                if tool == "spaCy Analysis":
                    result = analyze_spacy(text_input)

                    st.success("spaCy Analysis Completed")

                    st.subheader("Tokens")
                    st.write(result["tokens"])

                    st.subheader("POS Tagging")
                    st.dataframe(result["pos"])

                    st.subheader("Named Entities")
                    st.dataframe(result["entities"])

                    st.subheader("Lemmatization")
                    st.dataframe(result["lemmas"])

                elif tool == "Stanza Analysis":
                    result = analyze_stanza(text_input)

                    st.success("Stanza Analysis Completed")

                    st.subheader("Tokens")
                    st.write(result["tokens"])

                    st.subheader("POS Tagging")
                    st.dataframe(result["pos"])

                    st.subheader("Named Entities")
                    st.dataframe(result["entities"])

                    st.subheader("Dependency Parsing")
                    st.dataframe(result["dependencies"])

                elif tool == "Text Summarization":

                    summary = summarize_text(
                        text_input,
                        method,
                        sentence_count
                    )

                    st.success("Summarization Completed")

                    st.subheader("Original Text")
                    st.write(text_input)

                    st.subheader("Generated Summary")
                    st.info(summary)

                    st.write(
                        f"Original words: {len(text_input.split())}"
                    )

                    st.write(
                        f"Summary words: {len(summary.split())}"
                    )

            except Exception as e:
                st.error(f"Error: {e}")

st.divider()

st.caption("NLP Studio | Powered by Python and Streamlit")