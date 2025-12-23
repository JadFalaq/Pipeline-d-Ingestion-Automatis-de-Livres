# ML Service for Book Processing Pipeline

This is the machine learning service component of the book processing pipeline. It provides REST API endpoints for summarization, Q&A generation, translation, and text-to-speech conversion.

## Features

- **Summarization**: Generate summaries in different styles (chapter_blinkist, two_pages, one_paragraph)
- **Q&A Generation**: Create question-answer pairs from text content
- **Translation**: Translate text to French and Arabic using NLLB and argos-translate
- **Text-to-Speech**: Convert text to audio using Coqui TTS and gTTS fallback

## Setup

### Prerequisites

- Python 3.8+
- Virtual environment (recommended)
- CUDA-compatible GPU (optional, for better performance)

### Installation

1. Create and activate virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set environment variables (copy from `.env.example`):
```bash
cp ../.env.example .env
# Edit .env file as needed
```

### GPU Setup (Optional)

For GPU acceleration, ensure you have:
- CUDA toolkit installed
- PyTorch with CUDA support
- Sufficient GPU memory (8GB+ recommended)

To enable GPU:
```bash
# Install PyTorch with CUDA (adjust version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Running the Service

### Development Mode
```bash
python app.py
```

### Production Mode
```bash
export DEBUG=False
export PORT=5000
python app.py
```

The service will be available at `http://localhost:5000`

## API Endpoints

### Health Check
```bash
curl -X POST http://localhost:5000/health
```

### Summarization
```bash
curl -X POST http://localhost:5000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your text here...",
    "style": "chapter_blinkist",
    "max_length": 300
  }'
```

Supported styles:
- `chapter_blinkist`: Bullet-point summary with key insights
- `two_pages`: Comprehensive 2-page summary
- `one_paragraph`: Concise single paragraph

### Q&A Generation
```bash
curl -X POST http://localhost:5000/qa/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your text here...",
    "min_questions": 20,
    "context": "Optional context"
  }'
```

### Translation
```bash
curl -X POST http://localhost:5000/translate \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Text 1", "Text 2"],
    "targets": ["fr", "ar"],
    "source": "en"
  }'
```

Supported languages:
- `en`: English
- `fr`: French
- `ar`: Arabic
- `es`: Spanish
- `de`: German

### Text-to-Speech
```bash
curl -X POST http://localhost:5000/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Text to convert to speech",
    "language": "fr",
    "voice": "optional_voice_id"
  }'
```

Returns base64-encoded WAV audio data.

### Service Information
```bash
curl -X GET http://localhost:5000/info
```

## Configuration

Key configuration options in `config.py`:

- `DEVICE`: Computing device (auto, cuda, cpu)
- `SUMMARIZATION_MODEL`: HuggingFace model for summarization
- `TRANSLATION_MODEL`: Model for translation
- `TTS_ENGINE`: TTS engine (coqui or gtts)
- `MAX_INPUT_LENGTH`: Maximum input text length
- `LOAD_IN_8BIT`: Enable 8-bit model loading for memory efficiency

## Model Information

### Default Models

- **Summarization**: `google/flan-t5-base` (CPU) / `google/flan-t5-large` (GPU)
- **Q&A**: `google/flan-t5-base`
- **Translation**: `facebook/nllb-200-distilled-600M`
- **TTS**: Coqui TTS multilingual model

### Model Caching

Models are cached in `./models_cache/` directory. First run will download models (several GB).

## Performance Optimization

### GPU Usage
- Automatic GPU detection and usage
- Mixed precision (FP16) on compatible GPUs
- Optional 8-bit quantization for memory efficiency

### CPU Fallback
- Automatic fallback to CPU if GPU unavailable
- Optimized for CPU inference
- Smaller models for CPU deployment

### Memory Management
- Text chunking for large inputs
- Batch processing for multiple texts
- Model unloading for memory constraints

## Troubleshooting

### Common Issues

1. **CUDA out of memory**:
   - Reduce batch size
   - Enable 8-bit loading: `LOAD_IN_8BIT=True`
   - Use smaller models

2. **Model download fails**:
   - Check internet connection
   - Verify HuggingFace Hub access
   - Clear model cache and retry

3. **Translation not working**:
   - Ensure argos-translate packages installed
   - Check language code compatibility
   - Verify NLLB model loaded correctly

4. **TTS fails**:
   - Install system audio dependencies
   - Check language support
   - Fallback to gTTS if Coqui fails

### Logging

Enable debug logging:
```bash
export DEBUG=True
python app.py
```

Logs show:
- Model loading progress
- Processing steps
- Error details
- Performance metrics

## Development

### Adding New Models

1. Update `config.py` with new model names
2. Modify pipeline classes in `pipelines/`
3. Test with sample inputs
4. Update documentation

### Custom Endpoints

Add new endpoints in `app.py`:
```python
@app.route('/custom', methods=['POST'])
def custom_endpoint():
    # Implementation
    pass
```

### Testing

Test individual components:
```bash
# Test summarization
python -c "from pipelines.seq2seq_prompt import SummarizationPipeline; p = SummarizationPipeline(); print(p.generate_summary('Test text', 'one_paragraph'))"

# Test translation
python -c "from pipelines.translator import TranslationPipeline; p = TranslationPipeline(); print(p.translate('Hello', 'en', 'fr'))"
```
