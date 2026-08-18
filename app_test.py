import os
import streamlit as st

folder = "data"

st.title("Text File Loader")

docs = []
for file in os.listdir(folder):
    path = os.path.join(folder, file)
    if file.endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            docs.append(f.read())

st.write("Loaded documents:", docs)
