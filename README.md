# Book Processing Pipeline - Exercise 2

A complete automated pipeline for processing books (PDF/EPUB) with AI-powered summarization, Q&A generation, translation, and text-to-speech conversion. The pipeline is orchestrated using Apache Airflow in Docker containers and uses a local ML service for AI processing.

## 🎯 Features

- **Book Ingestion**: Automatic discovery and parsing of PDF/EPUB files
- **AI Summarization**: Multiple summary styles (Blinkist-style, 2-page, 1-paragraph)
- **Q&A Generation**: Minimum 20 relevant question-answer pairs per book
- **Multi-language Translation**: French and Arabic translations
- **Text-to-Speech**: Audio generation for summaries
- **Orchestration**: Airflow DAG with dynamic task mapping
- **Scalable Architecture**: Containerized Airflow + Local ML service

## 📁 Project Structure

```
exercice2_book_pipeline/
├── docker-compose.yml              # Airflow services orchestration
├── .env.example                    # Environment variables template
├── README.md                       # This file
├── airflow/                        # Airflow configuration
│   ├── Dockerfile                  # Airflow container setup
│   ├── requirements-airflow.txt    # Airflow dependencies
│   ├── dags/
│   │   └── exercise2_books_ingestion.py  # Main DAG
│   └── utils/                      # Airflow utilities
│       ├── book_parser.py          # PDF/EPUB parsing
│       ├── io.py                   # File I/O operations
│       └── ml_client.py            # ML service client
├── ml_service/                     # ML service (runs locally)
│   ├── app.py                      # Flask API server
│   ├── config.py                   # ML service configuration
│   ├── requirements.txt            # ML dependencies
│   ├── README.md                   # ML service documentation
│   └── pipelines/                  # ML processing pipelines
│       ├── seq2seq_prompt.py       # Summarization & Q&A
│       ├── text_chunking.py        # Text processing utilities
│       ├── translator.py           # Translation pipeline
│       └── tts_engine.py           # Text-to-speech pipeline
└── data/                           # Data directories
    ├── books/                      # Input books (PDF/EPUB)
    └── outputs/                    # Generated outputs
        └── <book_id>/
            └── <timestamp>/
                ├── book.json               # Parsed book structure
                ├── chapter_summaries.json  # Chapter summaries
                ├── summary_2pages.txt      # 2-page summary
                ├── summary_1para.txt       # 1-paragraph summary
                ├── qa.json                 # Q&A pairs
                ├── translations.json       # All translations
                ├── tts_summary_fr.wav      # French audio
                └── run_metadata.json       # Processing metadata
```

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.8+ (for ML service)
- 8GB+ RAM (16GB+ recommended)
- GPU with 8GB+ VRAM (optional, for better performance)

### 1. Clone and Setup

```bash
git clone <repository-url>
cd exercice2_book_pipeline

# Copy environment configuration
cp .env.example .env
# Edit .env file if needed
```

### 2. Setup ML Service

```bash
cd ml_service

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start ML service
python app.py
```

The ML service will start on `http://localhost:5000` and download required models on first run.

### 3. Setup Airflow

In a new terminal:

```bash
# Return to project root
cd exercice2_book_pipeline

# Initialize Airflow (first time only)
docker-compose up airflow-init

# Start Airflow services
docker-compose up -d
```

Airflow will be available at `http://localhost:8080` (admin/admin)

### 4. Add Books and Run Pipeline

```bash
# Add your PDF/EPUB books to the data/books/ directory
cp /path/to/your/books/*.pdf data/books/
cp /path/to/your/books/*.epub data/books/

# Access Airflow UI at http://localhost:8080
# Enable and trigger the 'exercise2_books_ingestion' DAG
```

## 📖 Usage

### Adding Books

Place PDF or EPUB files in the `data/books/` directory:

```bash
data/books/
├── book1.pdf
├── book2.epub
└── book3.pdf
```

### Running the Pipeline

1. **Access Airflow UI**: Navigate to `http://localhost:8080`
2. **Login**: Use `airflow` / `airflow` (or credentials from `.env`)
3. **Enable DAG**: Toggle the `exercise2_books_ingestion` DAG to ON
4. **Trigger Run**: Click the play button to start processing

### Monitoring Progress

- **Airflow UI**: Monitor task progress, logs, and failures
- **ML Service Logs**: Check ML service terminal for processing details
- **Output Files**: Results appear in `data/outputs/<book_id>/<timestamp>/`

### Accessing Results

After successful processing, each book will have:

```
data/outputs/book_name/20241223_143000/
├── book.json                 # Parsed book structure
├── chapter_summaries.json    # Blinkist-style chapter summaries
├── summary_2pages.txt        # Comprehensive summary
├── summary_1para.txt         # Concise summary
├── qa.json                   # 20+ Q&A pairs
├── translations.json         # French & Arabic translations
├── tts_summary_fr.wav        # French audio summary
└── run_metadata.json         # Processing metadata
```

## ⚙️ Configuration

### Environment Variables

Key variables in `.env`:

```bash
# Airflow
AIRFLOW_UID=50000
_AIRFLOW_WWW_USER_USERNAME=airflow
_AIRFLOW_WWW_USER_PASSWORD=airflow

# ML Service
ML_SERVICE_URL=http://host.docker.internal:5000
DEBUG=False

# Models (adjust based on your hardware)
SUMMARIZATION_MODEL=google/flan-t5-base      # or flan-t5-large for GPU
TRANSLATION_MODEL=facebook/nllb-200-distilled-600M
TTS_ENGINE=coqui                             # or gtts for fallback
LOAD_IN_8BIT=False                           # True for memory efficiency
```

### GPU Configuration

For GPU acceleration:

1. **Install CUDA toolkit** on your host machine
2. **Install PyTorch with CUDA** in ML service venv:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```
3. **Set environment variables**:
   ```bash
   DEVICE=cuda
   SUMMARIZATION_MODEL_LARGE=google/flan-t5-large
   LOAD_IN_8BIT=True  # If memory is limited
   ```

### CPU-Only Setup

For CPU-only deployment:

```bash
DEVICE=cpu
SUMMARIZATION_MODEL=google/flan-t5-base
TTS_ENGINE=gtts
```

## 🔧 Advanced Configuration

### Custom Models

Edit `ml_service/config.py` to use different models:

```python
SUMMARIZATION_MODEL = 'facebook/bart-large-cnn'
TRANSLATION_MODEL = 'Helsinki-NLP/opus-mt-en-fr'
```

### Processing Parameters

Adjust processing in `ml_service/config.py`:

```python
SUMMARY_STYLES = {
    'chapter_blinkist': {
        'max_length': 300,
        'prompt_template': "Custom prompt...",
    }
}
```

### Airflow Configuration

Modify `docker-compose.yml` for:
- Resource limits
- Additional workers
- Different executors

## 🐛 Troubleshooting

### Common Issues

#### 1. ML Service Not Responding
```bash
# Check if service is running
curl http://localhost:5000/health

# Check logs
cd ml_service
python app.py  # Run in foreground to see errors
```

#### 2. Airflow Connection Issues
```bash
# Check containers
docker-compose ps

# Check logs
docker-compose logs airflow-webserver
docker-compose logs airflow-scheduler
```

#### 3. GPU Memory Issues
```bash
# Enable 8-bit loading
export LOAD_IN_8BIT=True

# Use smaller models
export SUMMARIZATION_MODEL=google/flan-t5-small
```

#### 4. Model Download Failures
```bash
# Clear model cache
rm -rf ml_service/models_cache/

# Check internet connection and retry
```

#### 5. Book Parsing Errors
- Ensure books are valid PDF/EPUB files
- Check file permissions
- Verify file encoding

### Performance Optimization

#### For Low Memory Systems
```bash
# Use CPU-optimized setup
DEVICE=cpu
SUMMARIZATION_MODEL=google/flan-t5-small
TTS_ENGINE=gtts
LOAD_IN_8BIT=True
```

#### For High Performance
```bash
# Use GPU with large models
DEVICE=cuda
SUMMARIZATION_MODEL_LARGE=google/flan-t5-xl
LOAD_IN_8BIT=False
```

### Logs and Debugging

#### Airflow Logs
- **Web UI**: `http://localhost:8080` → DAGs → Task Logs
- **Container logs**: `docker-compose logs <service-name>`

#### ML Service Logs
- **Console output**: Run `python app.py` in foreground
- **Debug mode**: Set `DEBUG=True` in `.env`

## 📊 Pipeline Details

### DAG Structure

The `exercise2_books_ingestion` DAG includes:

1. **discover_books**: Find all books in `/opt/airflow/data/books/`
2. **parse_book**: Extract text and structure (dynamic mapping)
3. **summarize_chapters**: Generate Blinkist-style summaries
4. **summarize_book_two_pages**: Create comprehensive summary
5. **summarize_book_one_paragraph**: Generate concise summary
6. **generate_qa**: Create 20+ Q&A pairs
7. **translate_all**: Translate to French and Arabic
8. **tts_one_paragraph**: Generate French audio
9. **validate_outputs**: Verify all files created

### ML Service Endpoints

- `POST /health`: Service health check
- `POST /summarize`: Text summarization
- `POST /qa/generate`: Q&A generation
- `POST /translate`: Multi-language translation
- `POST /tts`: Text-to-speech conversion
- `GET /info`: Service capabilities

### Data Flow

```
Books (PDF/EPUB) → Parse → Summarize → Generate Q&A → Translate → TTS → Validate
                     ↓         ↓           ↓          ↓       ↓
                 book.json  summaries   qa.json  translations audio
```

## 🔒 Security Considerations

- **API Access**: ML service runs on localhost only
- **File Permissions**: Ensure proper Docker volume permissions
- **Model Security**: Models downloaded from HuggingFace Hub
- **Data Privacy**: All processing happens locally

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## 📄 License

This project is licensed under the MIT License.

## 🆘 Support

For issues and questions:

1. Check this README and ML service README
2. Review Airflow and ML service logs
3. Verify environment configuration
4. Test individual components

## 🔄 Updates and Maintenance

### Updating Models
```bash
# Clear model cache to download latest versions
rm -rf ml_service/models_cache/
```

### Updating Dependencies
```bash
# Update Airflow dependencies
cd airflow
pip install -r requirements-airflow.txt --upgrade

# Update ML dependencies
cd ../ml_service
pip install -r requirements.txt --upgrade
```

### Backup and Recovery
```bash
# Backup outputs
tar -czf book_outputs_backup.tar.gz data/outputs/

# Backup Airflow database
docker-compose exec postgres pg_dump -U airflow airflow > airflow_backup.sql
```
