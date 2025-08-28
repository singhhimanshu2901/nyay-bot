import tkinter as tk
from tkinter import scrolledtext, messagebox
import os
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Download Constitution if not present
def download_constitution(file_path="constitution_of_india.txt"):
    if not os.path.exists(file_path):
        url = "https://raw.githubusercontent.com/OpenAI-research-sample/indian-constitution-dataset/main/constitution.txt"
        response = requests.get(url)
        if response.status_code == 200:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(response.text)
        else:
            messagebox.showerror("Error", "Failed to download Constitution file.")
    return file_path

# Preprocess text
def preprocess_text(text):
    text = re.sub(r"\s+", " ", text)
    return text

# Load Constitution
file_path = download_constitution()
with open(file_path, "r", encoding="utf-8") as f:
    constitution_text = preprocess_text(f.read())

# Split into chunks
chunks = [constitution_text[i:i+1000] for i in range(0, len(constitution_text), 1000)]

# Vectorize
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(chunks)

# Function to answer questions
def get_answer(query):
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, X)
    idx = similarity.argmax()
    return chunks[idx]

# GUI
def ask_question():
    query = entry.get()
    if not query.strip():
        messagebox.showwarning("Input Error", "Please enter a question.")
        return
    answer = get_answer(query)
    chat_window.insert(tk.END, f"You: {query}\n", "user")
    chat_window.insert(tk.END, f"NYAY Bot: {answer}\n\n", "bot")
    entry.delete(0, tk.END)

# Tkinter Setup
root = tk.Tk()
root.title("NYAY - Legal Chatbot")
root.geometry("700x500")

chat_window = scrolledtext.ScrolledText(root, wrap=tk.WORD, state="normal", font=("Arial", 11))
chat_window.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

chat_window.tag_config("user", foreground="blue")
chat_window.tag_config("bot", foreground="green")

frame = tk.Frame(root)
frame.pack(pady=5)

entry = tk.Entry(frame, width=60, font=("Arial", 12))
entry.pack(side=tk.LEFT, padx=5)

ask_button = tk.Button(frame, text="Ask", command=ask_question, bg="black", fg="white")
ask_button.pack(side=tk.LEFT)

root.mainloop()
