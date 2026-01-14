# Automatic-Ticket-Classification-using-LSTM-Generative-AI
An end-to-end AI-powered customer support automation system that classifies customer tickets using a Many-to-One LSTM model and generates automated, polite acknowledgment replies using Google Gemini (Generative AI).

📌 Project Overview

Customer support teams handle thousands of tickets daily. Manual ticket classification is slow, error-prone, and costly.

This project solves that problem by:

Automatically classifying customer support tickets into appropriate queues

Generating instant acknowledgment replies using Generative AI

Handling real-world challenges like missing data, memory constraints, and API failures

🎯 Key Features

✅ Text preprocessing & tokenization

✅ Many-to-One LSTM for multi-class classification

✅ Train–validation split & batch-wise training

✅ Evaluation using Accuracy, Precision, Recall, F1-score

✅ Generative AI integration (Google Gemini)

✅ Robust fallback reply if API fails

✅ Memory-optimized & production-safe pipeline

🧠 Tech Stack

Programming Language: Python

Deep Learning: PyTorch

NLP: NLTK

Dataset: Hugging Face Datasets

Evaluation: Scikit-learn

Generative AI: Google Gemini API

📂 Project Structure
ticket-classification-rnn/
│
├── config.py               # Configuration & hyperparameters
├── data_loader.py          # Dataset loading
├── preprocessing.py        # Text cleaning & encoding
├── model.py                # LSTM model architecture
├── train.py                # Model training logic
├── evaluate.py             # Evaluation metrics
├── gemini_reply.py         # Generative AI reply generation
├── run_pipeline.py         # End-to-end execution
├── requirements.txt        # Dependencies
└── README.md               # Project documentation

📊 Dataset Details

Source: Hugging Face

Dataset Name: Tobi-Bueck/customer-support-tickets

Input: body (ticket text)

Target: queue (department category)

This is a real-world dataset containing missing and noisy data, handled carefully during preprocessing.

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/your-username/ticket-classification-rnn.git
cd ticket-classification-rnn

2️⃣ Create Virtual Environment (Optional)
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\\Scripts\\activate    # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

🔑 Gemini API Configuration

Update your API key in config.py:

GEMINI_API_KEY = "YOUR_API_KEY"


⚠️ Do NOT expose API keys in public repositories.

▶️ How to Run the Project
python run_pipeline.py

🧪 Execution Flow
Ticket Text
   ↓
Text Cleaning & Tokenization
   ↓
LSTM Classification
   ↓
Predicted Queue
   ↓
Gemini / Fallback Reply
   ↓
Final Output

📈 Sample Output
Predicted Queue: Billing

Gemini Reply:
Thank you for reaching out to us. We have received your request and our support
team will review it and get back to you shortly.

📊 Evaluation Metrics

Accuracy

Precision

Recall

F1-score

Confusion Matrix

🧠 Business Use Cases

Automated ticket routing

Faster customer response

Reduced manual workload

Improved customer satisfaction

Cost optimization for support teams

🚀 Future Enhancements

BiLSTM with Attention mechanism

REST API deployment (FastAPI/Flask)

Real-time ticket classification

Personalized response generation

CRM system integration

🏁 Conclusion

This project demonstrates how Deep Learning and Generative AI can be combined to automate customer support workflows efficiently. The solution is scalable, robust, and suitable for real-world enterprise deployment.

📚 References

Hugging Face Datasets Documentation

PyTorch Official Documentation

NLTK Documentation

Google Generative AI Documentation

🙌 Acknowledgments

Special thanks to GUVI / HCL Mentors for guidance and support throughout the project.
