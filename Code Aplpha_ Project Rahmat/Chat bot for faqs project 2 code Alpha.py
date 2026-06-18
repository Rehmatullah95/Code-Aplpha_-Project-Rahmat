import tkinter as tk
from tkinter import ttk, scrolledtext
import nltk
import string
import threading
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── FAQ Database ──
FAQS = [
    ("What is Artificial Intelligence?", "Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed to think and learn like humans."),
    ("What is Machine Learning?", "Machine Learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed."),
    ("What is Deep Learning?", "Deep Learning is a subset of Machine Learning that uses neural networks with many layers to analyze data and make decisions."),
    ("What is a Neural Network?", "A Neural Network is a series of algorithms that mimic the human brain to recognize patterns and solve complex problems."),
    ("What is Python?", "Python is a high-level, easy-to-learn programming language widely used in AI, Machine Learning, web development, and data science."),
    ("What is NLP?", "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and generate human language."),
    ("What is Data Science?", "Data Science is an interdisciplinary field that uses scientific methods, algorithms, and systems to extract knowledge from structured and unstructured data."),
    ("What is a chatbot?", "A chatbot is a software application designed to simulate human conversation through text or voice interactions."),
    ("What is Computer Vision?", "Computer Vision is a field of AI that trains computers to interpret and understand visual information from images and videos."),
    ("What is an Algorithm?", "An algorithm is a step-by-step set of instructions or rules designed to solve a problem or complete a task."),
    ("What is Big Data?", "Big Data refers to extremely large datasets that cannot be processed by traditional data processing tools due to their volume, velocity, and variety."),
    ("What is Cloud Computing?", "Cloud Computing is the delivery of computing services like storage, servers, and software over the internet instead of local hardware."),
    ("What is Supervised Learning?", "Supervised Learning is a type of Machine Learning where the model is trained on labeled data with input-output pairs."),
    ("What is Unsupervised Learning?", "Unsupervised Learning is a type of Machine Learning where the model finds hidden patterns in data without labeled responses."),
    ("What is Reinforcement Learning?", "Reinforcement Learning is a type of ML where an agent learns by interacting with an environment and receiving rewards or penalties."),
    ("What is an API?", "An API (Application Programming Interface) is a set of rules that allows different software applications to communicate with each other."),
    ("What is a dataset?", "A dataset is a collection of related data organized in a structured format, commonly used for training and testing machine learning models."),
    ("What is feature engineering?", "Feature engineering is the process of selecting, transforming, or creating input variables to improve the performance of a machine learning model."),
    ("What is overfitting?", "Overfitting occurs when a machine learning model learns the training data too well and performs poorly on new, unseen data."),
    ("What is underfitting?", "Underfitting occurs when a model is too simple to capture the underlying patterns in the data, resulting in poor performance."),
    ("How do I start learning AI?", "Start with Python basics, then learn libraries like NumPy, Pandas, and Scikit-learn. Take online courses on Coursera or YouTube for AI and ML fundamentals."),
    ("What is the difference between AI and ML?", "AI is the broader concept of machines being able to carry out tasks smartly. ML is a specific subset of AI that learns from data."),
    ("What is a model in ML?", "A model in ML is a mathematical representation trained on data to make predictions or decisions without being explicitly programmed for each task."),
    ("What is training data?", "Training data is the dataset used to teach a machine learning model by showing it examples so it can learn patterns and relationships."),
    ("What is testing data?", "Testing data is a separate dataset used to evaluate the performance of a trained machine learning model on unseen examples."),
]

# ── NLP Preprocessing ──
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

# Preprocess all FAQ questions
faq_questions = [q for q, a in FAQS]
faq_answers   = [a for q, a in FAQS]
processed_questions = [preprocess(q) for q in faq_questions]

def get_best_answer(user_input, threshold=0.15):
    processed_input = preprocess(user_input)
    all_texts = processed_questions + [processed_input]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    similarity = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    best_idx = similarity.argmax()
    best_score = similarity[0][best_idx]
    if best_score < threshold:
        return None, 0
    return faq_answers[best_idx], best_score

# ── GUI App ──
class ChatbotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 FAQ Chatbot — AI Assistant")
        self.root.geometry("750x680")
        self.root.resizable(True, True)
        self.root.configure(bg="#0d0f14")
        self.build_ui()

    def build_ui(self):
        BG      = "#0d0f14"
        SURFACE = "#161a23"
        CARD    = "#1e2330"
        BORDER  = "#2a3040"
        ACCENT  = "#6c63ff"
        TEXT    = "#e8eaf0"
        MUTED   = "#7a8299"

        # ── Header ──
        header = tk.Frame(self.root, bg=BG)
        header.pack(pady=(24, 8))
        tk.Label(header, text="🤖 FAQ Chatbot", font=("Segoe UI", 22, "bold"),
                 fg=ACCENT, bg=BG).pack()
        tk.Label(header, text="Ask me anything about AI, ML, Python & more!",
                 font=("Segoe UI", 9), fg=MUTED, bg=BG).pack()

        # ── Chat Window ──
        chat_frame = tk.Frame(self.root, bg=SURFACE,
                              highlightbackground=BORDER, highlightthickness=1)
        chat_frame.pack(padx=30, pady=(8, 6), fill="both", expand=True)

        self.chat_area = scrolledtext.ScrolledText(
            chat_frame, font=("Segoe UI", 10), bg=SURFACE, fg=TEXT,
            bd=0, relief="flat", wrap="word", state="disabled",
            padx=14, pady=14, cursor="arrow"
        )
        self.chat_area.pack(fill="both", expand=True)

        # Text tags for styling
        self.chat_area.tag_config("bot_name",  foreground=ACCENT,  font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("bot_text",  foreground=TEXT,    font=("Segoe UI", 10))
        self.chat_area.tag_config("user_name", foreground="#34d399", font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("user_text", foreground="#c8d0e0", font=("Segoe UI", 10))
        self.chat_area.tag_config("muted",     foreground=MUTED,   font=("Segoe UI", 9, "italic"))
        self.chat_area.tag_config("divider",   foreground="#2a3040")

        # ── Suggested Questions ──
        suggest_frame = tk.Frame(self.root, bg=BG)
        suggest_frame.pack(padx=30, pady=(0, 6), fill="x")

        tk.Label(suggest_frame, text="💡 Try asking:",
                 font=("Segoe UI", 8, "bold"), fg=MUTED, bg=BG).pack(side="left", padx=(0,8))

        suggestions = ["What is AI?", "What is Python?", "What is NLP?"]
        for s in suggestions:
            tk.Button(suggest_frame, text=s, font=("Segoe UI", 8),
                      fg=ACCENT, bg=CARD, bd=0, cursor="hand2",
                      activebackground=BORDER, activeforeground=ACCENT,
                      padx=8, pady=3,
                      command=lambda q=s: self.use_suggestion(q)).pack(side="left", padx=3)

        # ── Input Area ──
        input_frame = tk.Frame(self.root, bg=SURFACE,
                               highlightbackground=BORDER, highlightthickness=1)
        input_frame.pack(padx=30, pady=(0, 20), fill="x")

        self.input_field = tk.Entry(
            input_frame, font=("Segoe UI", 11), bg=SURFACE, fg=TEXT,
            bd=0, relief="flat", insertbackground=TEXT
        )
        self.input_field.pack(side="left", fill="x", expand=True, padx=14, pady=12)
        self.input_field.bind("<Return>", lambda e: self.send_message())
        self.input_field.focus_set()

        tk.Button(input_frame, text="Send ➤", font=("Segoe UI", 10, "bold"),
                  fg="white", bg=ACCENT, bd=0, cursor="hand2",
                  activebackground="#5a52e0", activeforeground="white",
                  padx=16, pady=8,
                  command=self.send_message).pack(side="right", padx=6, pady=6)

        # Welcome message
        self.add_bot_message("Hello! 👋 I'm your AI FAQ Assistant. Ask me anything about AI, Machine Learning, Python, or related topics!")

    def add_bot_message(self, text):
        self.chat_area.config(state="normal")
        self.chat_area.insert("end", "\n🤖 Bot:  ", "bot_name")
        self.chat_area.insert("end", text + "\n", "bot_text")
        self.chat_area.config(state="disabled")
        self.chat_area.see("end")

    def add_user_message(self, text):
        self.chat_area.config(state="normal")
        self.chat_area.insert("end", "\n👤 You:  ", "user_name")
        self.chat_area.insert("end", text + "\n", "user_text")
        self.chat_area.config(state="disabled")
        self.chat_area.see("end")

    def add_typing(self):
        self.chat_area.config(state="normal")
        self.chat_area.insert("end", "\n🤖 Bot:  typing...\n", "muted")
        self.chat_area.config(state="disabled")
        self.chat_area.see("end")

    def remove_typing(self):
        self.chat_area.config(state="normal")
        content = self.chat_area.get("1.0", "end")
        if "typing..." in content:
            idx = content.rfind("\n🤖 Bot:  typing...\n")
            if idx != -1:
                line_start = content[:idx].count("\n") + 1
                self.chat_area.delete(f"{line_start}.0", f"{line_start + 1}.0")
        self.chat_area.config(state="disabled")

    def send_message(self):
        user_input = self.input_field.get().strip()
        if not user_input:
            return
        self.input_field.delete(0, "end")
        self.add_user_message(user_input)
        self.add_typing()
        t = threading.Thread(target=self.process_response, args=(user_input,))
        t.daemon = True
        t.start()

    def process_response(self, user_input):
        import time
        time.sleep(0.6)  # Small delay for natural feel
        answer, score = get_best_answer(user_input)
        self.root.after(0, self.remove_typing)
        if answer:
            self.root.after(50, lambda: self.add_bot_message(answer))
        else:
            self.root.after(50, lambda: self.add_bot_message(
                "Sorry, I don't have an answer for that. Try asking about AI, ML, Python, NLP, or Deep Learning!"))

    def use_suggestion(self, question):
        self.input_field.delete(0, "end")
        self.input_field.insert(0, question)
        self.send_message()


# ── Run ──
if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotApp(root)
    root.mainloop()