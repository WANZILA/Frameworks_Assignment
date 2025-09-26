import re

BASIC_STOPWORDS = set(("""
a an the and or for of in to with on at by is are was were be been being from
this that these those it its as into over after before during within without among
about across between under above more most other some such no nor not only own
same so than too very can will just should might may one two three four five
covid covid-19 coronavirus sars-cov-2 study research paper data analysis
""").split())

def clean_and_tokenize(text: str):
    """Lowercase, remove non-letters, split, and drop short tokens/stopwords."""
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r"[^a-z\s-]", " ", text)
    tokens = [t for t in re.split(r"\s+", text) if len(t) > 2 and t not in BASIC_STOPWORDS]
    return tokens