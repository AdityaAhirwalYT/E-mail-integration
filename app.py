from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import os
import logging
import asyncio
import json
import imaplib
import smtplib
import email
from email.header import decode_header
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import threading
import time
from contextlib import asynccontextmanager
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain.chains import RetrievalQA
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
rag_chain = None

# Email configuration
EMAIL_CONFIG = {
    "IMAP_SERVER": os.getenv("IMAP_SERVER", "imap.gmail.com"),
    "IMAP_PORT": int(os.getenv("IMAP_PORT", "993")),
    "SMTP_SERVER": os.getenv("SMTP_SERVER", "smtp.gmail.com"),
    "SMTP_PORT": int(os.getenv("SMTP_PORT", "587")),
    "EMAIL": os.getenv("BOT_EMAIL", ""),
    "PASSWORD": os.getenv("BOT_EMAIL_PASSWORD", ""),
    "CHECK_INTERVAL": int(os.getenv("EMAIL_CHECK_INTERVAL", "30"))
}

# 🔐 AUTHORIZED SENDERS LIST
AUTHORIZED_SENDERS = [
    "your-email@gmail.com",
    "your-personal@gmail.com", 
    "itservices@byldgroup.com"
]

AUTHORIZED_DOMAINS = [
    "@gmail.com",
    "@byldgroup.com"
]

def is_sender_authorized(sender_email: str) -> bool:
    """Check if sender is authorized to receive replies"""
    sender_email = sender_email.lower().strip()
    
    if sender_email in [email.lower() for email in AUTHORIZED_SENDERS]:
        return True
    
    for domain in AUTHORIZED_DOMAINS:
        if sender_email.endswith(domain.lower()):
            return True
    
    return False

# Pydantic models
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    answer: str
    status: str = "success"

# RAG Pipeline Functions
def initialize_rag_pipeline():
    """Initialize RAG pipeline with your documents"""
    try:
        logger.info("🔄 Initializing RAG pipeline...")
        
        folder_path = os.getenv("HTML_FOLDER", r"C:\Users\Lenovo\Downloads\Byld_url")
        logger.info(f"📁 Loading documents from: {folder_path}")
        
        # Load documents
        loader = DirectoryLoader(
            folder_path, 
            glob="**/*.html", 
            loader_cls=UnstructuredFileLoader, 
            show_progress=True
        )
        documents = loader.load()
        logger.info(f"📄 Loaded {len(documents)} documents")
        
        # Split documents - ✅ Increased chunk size for detailed answers
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,  # ✅ Increased for more context
            chunk_overlap=200  # ✅ Better overlap
        )
        splitted_docs = text_splitter.split_documents(documents)
        logger.info(f"✂️ Split into {len(splitted_docs)} chunks")
        
        # Create embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Create vector store
        vectorstore = FAISS.from_documents(splitted_docs, embeddings)
        logger.info("🗃️ Vector store created successfully")
        
        # Initialize LLM - ✅ Settings for detailed responses
        llm = ChatNVIDIA(
            model="meta/llama-3.1-8b-instruct",
            streaming=False,
            temperature=0.4,  # ✅ Slightly higher for more detailed responses
            max_tokens=1000   # ✅ Allow longer responses
        )
        
        # Create RAG chain - ✅ More documents for comprehensive answers
        global rag_chain
        rag_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 5})  # ✅ More relevant docs
        )
        
        logger.info("✅ RAG pipeline initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error initializing RAG pipeline: {str(e)}")
        return False

# Email Functions
def connect_to_email():
    """Connect to email server"""
    try:
        mail = imaplib.IMAP4_SSL(EMAIL_CONFIG["IMAP_SERVER"], EMAIL_CONFIG["IMAP_PORT"])
        mail.login(EMAIL_CONFIG["EMAIL"], EMAIL_CONFIG["PASSWORD"])
        logger.info("✅ Email connected successfully")
        return mail
    except Exception as e:
        logger.error(f"❌ Email connection failed: {str(e)}")
        return None

def send_email(to_email: str, subject: str, body: str):
    """Send reply email with clean professional format"""
    try:
        msg = MIMEMultipart()
        msg["From"] = EMAIL_CONFIG["EMAIL"]
        msg["To"] = to_email
        msg["Subject"] = subject if subject.startswith("Re:") else f"Re: {subject}"

        email_body = f"""Dear {to_email.split('@')[0].capitalize()},

Thank you for reaching out to our AI Assistant.

Here is the detailed response to your query:

═══════════════════════════════════════════════════════════════════════════════
{body.strip()}
═══════════════════════════════════════════════════════════════════════════════

If you need any further clarification or have additional questions, please feel free to reply to this email.

Best regards,
AI Assistant 🤖
IT Services Team
Byld Group

---
This is an automated response from our AI system.
        """.strip()

        msg.attach(MIMEText(email_body, "plain"))

        with smtplib.SMTP(EMAIL_CONFIG["SMTP_SERVER"], EMAIL_CONFIG["SMTP_PORT"]) as server:
            server.starttls()
            server.login(EMAIL_CONFIG["EMAIL"], EMAIL_CONFIG["PASSWORD"])
            server.sendmail(EMAIL_CONFIG["EMAIL"], to_email, msg.as_string())

        logger.info(f"✅ Email sent to {to_email}")
        return True

    except Exception as e:
        logger.error(f"❌ Failed to send email: {str(e)}")
        return False

def extract_query_from_email(email_body: str, subject: str) -> str:
    """Extract clean query from email"""
    lines = email_body.split('\n')
    clean_lines = []
    
    for line in lines:
        line = line.strip()
        if (line and 
            not line.startswith('>') and 
            not line.startswith('On ') and
            not line.startswith('From:') and 
            not line.startswith('Sent:') and
            not line.startswith('To:') and 
            not line.startswith('Subject:') and
            'wrote:' not in line.lower() and 
            len(line) > 5):
            clean_lines.append(line)
    
    query = ' '.join(clean_lines)
    if not query.strip():
        query = subject.replace('Re:', '').replace('Fwd:', '').strip()
    
    return query[:2000]  # ✅ Increased limit for detailed queries

def get_chatbot_response(query: str) -> str:
    """Get comprehensive response from RAG pipeline"""
    global rag_chain
    if not rag_chain:
        return "Chatbot not initialized."
    
    try:
        # ✅ Enhanced query for detailed response
        detailed_query = f"""Please provide a comprehensive and detailed answer to this question. 
        Include all relevant information, explanations, and context. 
        Make sure the answer is complete and informative:
        
        {query}
        
        Please provide a thorough response with:
        - Complete explanation
        - Relevant details
        - Any important context
        - Specific information related to the query"""
        
        result = rag_chain.invoke({"query": detailed_query})
        answer = result.get("result", "No answer found.")
        
        # ✅ Only basic cleanup, no truncation
        answer = answer.replace("Based on the provided context, ", "")
        answer = answer.replace("According to the information provided, ", "")
        
        # ✅ Ensure answer is comprehensive (no length limits)
        if len(answer.strip()) < 100:
            # If answer is too short, try original query
            result = rag_chain.invoke({"query": query})
            answer = result.get("result", "No detailed answer found.")
        
        return answer.strip()
        
    except Exception as e:
        logger.error(f"❌ RAG error: {e}")
        return "Error processing query. Please try again."

def process_unread_emails():
    """Process unread emails and send replies only to authorized senders"""
    mail = connect_to_email()
    if not mail:
        return
    
    try:
        mail.select('inbox')
        status, messages = mail.search(None, 'UNSEEN')
        
        if status != 'OK':
            return
        
        email_ids = messages[0].split()
        logger.info(f"📧 Found {len(email_ids)} unread emails")
        
        for email_id in email_ids:
            try:
                status, msg_data = mail.fetch(email_id, '(RFC822)')
                if status != 'OK':
                    continue
                
                email_message = email.message_from_bytes(msg_data[0][1])
                
                # Get sender
                from_header = email_message['From']
                sender_email = email.utils.parseaddr(from_header)[1]
                
                # Get subject
                subject = email_message['Subject']
                if subject:
                    subject, encoding = decode_header(subject)[0]
                    if isinstance(subject, bytes):
                        subject = subject.decode(encoding or 'utf-8')
                
                # Get body
                body = ""
                if email_message.is_multipart():
                    for part in email_message.walk():
                        if part.get_content_type() == "text/plain":
                            body = part.get_payload(decode=True).decode()
                            break
                else:
                    body = email_message.get_payload(decode=True).decode()
                
                logger.info(f"📧 Processing email from: {sender_email}")
                logger.info(f"📝 Subject: {subject}")
                
                # Authorization check
                if not is_sender_authorized(sender_email):
                    logger.warning(f"🚫 Unauthorized sender: {sender_email}")
                    continue
                
                logger.info(f"✅ Authorized sender: {sender_email}")
                
                # Extract query and get detailed response
                query = extract_query_from_email(body, subject)
                logger.info(f"🤖 Extracted query: {query[:200]}...")
                
                answer = get_chatbot_response(query)
                logger.info(f"📝 Generated detailed answer (length: {len(answer)})")
                
                # Send reply
                success = send_email(sender_email, subject, answer)
                if success:
                    logger.info(f"✅ Detailed reply sent to: {sender_email}")
                
            except Exception as e:
                logger.error(f"❌ Error processing email {email_id}: {str(e)}")
                continue
                
    except Exception as e:
        logger.error(f"❌ Error processing emails: {str(e)}")
    finally:
        mail.logout()

def email_monitor():
    """Background email monitoring"""
    logger.info("🔄 Email monitor started")
    while True:
        try:
            process_unread_emails()
            time.sleep(EMAIL_CONFIG["CHECK_INTERVAL"])
        except Exception as e:
            logger.error(f"❌ Email monitor error: {str(e)}")
            time.sleep(60)

# FastAPI Lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("🚀 Starting RAG API server...")
    success = initialize_rag_pipeline()
    if not success:
        raise RuntimeError("RAG pipeline initialization failed")
    
    # Start email monitor in background
    email_thread = threading.Thread(target=email_monitor, daemon=True)
    email_thread.start()
    logger.info("📧 Email monitor started in background")
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down RAG API server...")

# Create FastAPI app
app = FastAPI(
    title="RAG Email Chatbot - Detailed Answers",
    description="AI Chatbot with Email Integration - Provides comprehensive, detailed answers",
    version="3.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Endpoints
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "RAG Email Chatbot v3.0 - Detailed Answers! 🤖",
        "status": "healthy",
        "email_enabled": True,
        "security_enabled": True,
        "response_type": "Comprehensive & Detailed",
        "max_tokens": 1000,
        "authorized_senders": len(AUTHORIZED_SENDERS),
        "authorized_domains": len(AUTHORIZED_DOMAINS)
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    global rag_chain
    
    email_status = "healthy" if connect_to_email() else "unhealthy"
    
    return {
        "status": "healthy" if rag_chain is not None else "unhealthy",
        "rag_chain_initialized": rag_chain is not None,
        "email_status": email_status,
        "streaming_disabled": True,
        "response_mode": "Detailed Comprehensive Answers",
        "chunk_size": 1500,
        "retrieval_docs": 5
    }

@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """Ask a question to the RAG chatbot - Returns detailed comprehensive answer"""
    global rag_chain
    
    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not initialized."
        )

    try:
        logger.info(f"🤖 Processing detailed query: {request.query[:100]}...")
        
        # ✅ Get comprehensive detailed response
        answer = get_chatbot_response(request.query)
        
        logger.info(f"📝 Generated detailed answer (length: {len(answer)})")
        
        return QueryResponse(
            query=request.query,
            answer=answer,
            status="success"
        )
        
    except Exception as e:
        logger.error(f"❌ Error processing query: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error: {str(e)}"
        )

@app.get("/ask")
async def ask_question_get(query: str):
    """Ask a question via GET request - Returns detailed comprehensive answer"""
    request = QueryRequest(query=query)
    return await ask_question(request)

@app.post("/process-emails")
async def process_emails_manually():
    """Manually trigger email processing"""
    try:
        process_unread_emails()
        return {"status": "success", "message": "Emails processed with detailed responses"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

# Run the application
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
