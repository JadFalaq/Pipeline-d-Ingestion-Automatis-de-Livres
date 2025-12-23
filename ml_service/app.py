"""
Flask ML service for book processing pipeline.
Provides endpoints for summarization, Q&A generation, translation, and TTS.
"""
import os
import logging
import traceback
from flask import Flask, request, jsonify
from typing import Dict, List, Any
import base64

from config import Config
from pipelines.seq2seq_prompt import SummarizationPipeline, QAPipeline
from pipelines.translator import TranslationPipeline
from pipelines.tts_engine import TTSPipeline
from pipelines.text_chunking import TextChunker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)

# Initialize ML pipelines
logger.info("Initializing ML pipelines...")
try:
    summarization_pipeline = SummarizationPipeline()
    qa_pipeline = QAPipeline()
    translation_pipeline = TranslationPipeline()
    tts_pipeline = TTSPipeline()
    text_chunker = TextChunker()
    logger.info("All ML pipelines initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize ML pipelines: {e}")
    logger.error(traceback.format_exc())


@app.errorhandler(Exception)
def handle_exception(e):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {e}")
    logger.error(traceback.format_exc())
    return jsonify({
        'error': 'Internal server error',
        'message': str(e)
    }), 500


@app.route('/health', methods=['POST', 'GET'])
def health_check():
    """Health check endpoint."""
    try:
        # Test all pipelines
        pipeline_status = {
            'summarization': hasattr(summarization_pipeline, 'model') and summarization_pipeline.model is not None,
            'qa': hasattr(qa_pipeline, 'model') and qa_pipeline.model is not None,
            'translation': hasattr(translation_pipeline, 'model') and translation_pipeline.model is not None,
            'tts': hasattr(tts_pipeline, 'engine') and tts_pipeline.engine is not None
        }
        
        all_healthy = all(pipeline_status.values())
        
        return jsonify({
            'status': 'healthy' if all_healthy else 'degraded',
            'pipelines': pipeline_status,
            'gpu_available': summarization_pipeline.device.type == 'cuda' if hasattr(summarization_pipeline, 'device') else False
        }), 200 if all_healthy else 206
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 503


@app.route('/summarize', methods=['POST'])
def summarize():
    """
    Summarize text with different styles.
    
    Expected JSON payload:
    {
        "text": "text to summarize",
        "style": "chapter_blinkist|two_pages|one_paragraph",
        "max_length": 500  # optional
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data or 'style' not in data:
            return jsonify({
                'error': 'Missing required fields: text, style'
            }), 400
        
        text = data['text']
        style = data['style']
        max_length = data.get('max_length')
        
        if not text.strip():
            return jsonify({
                'error': 'Text cannot be empty'
            }), 400
        
        if style not in ['chapter_blinkist', 'two_pages', 'one_paragraph']:
            return jsonify({
                'error': 'Invalid style. Must be one of: chapter_blinkist, two_pages, one_paragraph'
            }), 400
        
        logger.info(f"Generating {style} summary for text of length {len(text)}")
        
        # Chunk text if it's too long
        chunks = text_chunker.chunk_text(text, max_chunk_size=2000)
        
        if len(chunks) > 1:
            # Summarize each chunk then combine
            chunk_summaries = []
            for i, chunk in enumerate(chunks):
                logger.info(f"Summarizing chunk {i+1}/{len(chunks)}")
                chunk_summary = summarization_pipeline.generate_summary(chunk, style, max_length)
                chunk_summaries.append(chunk_summary)
            
            # Combine chunk summaries
            combined_text = " ".join(chunk_summaries)
            final_summary = summarization_pipeline.generate_summary(combined_text, style, max_length)
        else:
            # Single chunk
            final_summary = summarization_pipeline.generate_summary(text, style, max_length)
        
        response = {
            'summary': final_summary,
            'style': style,
            'original_length': len(text),
            'summary_length': len(final_summary),
            'chunks_processed': len(chunks)
        }
        
        logger.info(f"Successfully generated {style} summary")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Summarization failed: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Summarization failed',
            'message': str(e)
        }), 500


@app.route('/qa/generate', methods=['POST'])
def generate_qa():
    """
    Generate Q&A pairs from text.
    
    Expected JSON payload:
    {
        "text": "text to generate questions from",
        "min_questions": 20,
        "context": "optional context"  # optional
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'Missing required field: text'
            }), 400
        
        text = data['text']
        min_questions = data.get('min_questions', 20)
        context = data.get('context', '')
        
        if not text.strip():
            return jsonify({
                'error': 'Text cannot be empty'
            }), 400
        
        if min_questions < 1:
            return jsonify({
                'error': 'min_questions must be at least 1'
            }), 400
        
        logger.info(f"Generating {min_questions} Q&A pairs for text of length {len(text)}")
        
        # Chunk text if necessary
        chunks = text_chunker.chunk_text(text, max_chunk_size=1500)
        
        all_qa_pairs = []
        
        for i, chunk in enumerate(chunks):
            logger.info(f"Generating Q&A for chunk {i+1}/{len(chunks)}")
            
            # Calculate questions per chunk
            questions_per_chunk = max(1, min_questions // len(chunks))
            if i == len(chunks) - 1:  # Last chunk gets remaining questions
                questions_per_chunk = min_questions - len(all_qa_pairs)
            
            chunk_qa_pairs = qa_pipeline.generate_qa_pairs(
                chunk, 
                num_questions=questions_per_chunk,
                context=context
            )
            
            all_qa_pairs.extend(chunk_qa_pairs)
            
            # Stop if we have enough questions
            if len(all_qa_pairs) >= min_questions:
                break
        
        # Ensure we have at least min_questions
        while len(all_qa_pairs) < min_questions and len(chunks) > 0:
            logger.info(f"Generating additional Q&A pairs (current: {len(all_qa_pairs)}, target: {min_questions})")
            additional_pairs = qa_pipeline.generate_qa_pairs(
                text[:2000],  # Use first part of text
                num_questions=min_questions - len(all_qa_pairs),
                context=context
            )
            all_qa_pairs.extend(additional_pairs)
        
        response = {
            'qa_pairs': all_qa_pairs[:min_questions],  # Limit to requested number
            'total_generated': len(all_qa_pairs[:min_questions]),
            'chunks_processed': len(chunks),
            'context': context
        }
        
        logger.info(f"Successfully generated {len(all_qa_pairs)} Q&A pairs")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Q&A generation failed: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Q&A generation failed',
            'message': str(e)
        }), 500


@app.route('/translate', methods=['POST'])
def translate():
    """
    Translate texts to target languages.
    
    Expected JSON payload:
    {
        "texts": ["text1", "text2", ...],
        "targets": ["fr", "ar"],
        "source": "en"  # optional, defaults to "en"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data or 'targets' not in data:
            return jsonify({
                'error': 'Missing required fields: texts, targets'
            }), 400
        
        texts = data['texts']
        targets = data['targets']
        source = data.get('source', 'en')
        
        if not isinstance(texts, list) or not texts:
            return jsonify({
                'error': 'texts must be a non-empty list'
            }), 400
        
        if not isinstance(targets, list) or not targets:
            return jsonify({
                'error': 'targets must be a non-empty list'
            }), 400
        
        # Filter out empty texts
        non_empty_texts = [text for text in texts if text and text.strip()]
        if not non_empty_texts:
            return jsonify({
                'error': 'No non-empty texts provided'
            }), 400
        
        logger.info(f"Translating {len(non_empty_texts)} texts from {source} to {targets}")
        
        translations = {}
        
        for target_lang in targets:
            logger.info(f"Translating to {target_lang}")
            
            target_translations = []
            for i, text in enumerate(texts):
                if text and text.strip():
                    try:
                        translated = translation_pipeline.translate(
                            text=text,
                            source_lang=source,
                            target_lang=target_lang
                        )
                        target_translations.append(translated)
                    except Exception as e:
                        logger.warning(f"Failed to translate text {i} to {target_lang}: {e}")
                        target_translations.append(f"Translation failed: {str(e)}")
                else:
                    target_translations.append("")
            
            translations[target_lang] = target_translations
        
        response = {
            'translations': translations,
            'source_language': source,
            'target_languages': targets,
            'total_texts': len(texts),
            'translated_texts': len(non_empty_texts)
        }
        
        logger.info(f"Successfully translated to {len(targets)} languages")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Translation failed',
            'message': str(e)
        }), 500


@app.route('/tts', methods=['POST'])
def text_to_speech():
    """
    Convert text to speech.
    
    Expected JSON payload:
    {
        "text": "text to convert",
        "language": "fr",  # optional, defaults to "fr"
        "voice": "voice_id"  # optional
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'Missing required field: text'
            }), 400
        
        text = data['text']
        language = data.get('language', 'fr')
        voice = data.get('voice')
        
        if not text.strip():
            return jsonify({
                'error': 'Text cannot be empty'
            }), 400
        
        logger.info(f"Generating TTS for text of length {len(text)} in language {language}")
        
        # Generate audio
        audio_data = tts_pipeline.generate_speech(
            text=text,
            language=language,
            voice=voice
        )
        
        # Encode audio as base64
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        
        response = {
            'audio_base64': audio_base64,
            'language': language,
            'text_length': len(text),
            'audio_format': 'wav'
        }
        
        if voice:
            response['voice'] = voice
        
        logger.info(f"Successfully generated TTS audio for {language}")
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"TTS generation failed: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'TTS generation failed',
            'message': str(e)
        }), 500


@app.route('/info', methods=['GET'])
def get_info():
    """Get service information and capabilities."""
    try:
        info = {
            'service': 'ML Book Processing Service',
            'version': '1.0.0',
            'endpoints': {
                '/health': 'Health check',
                '/summarize': 'Text summarization',
                '/qa/generate': 'Q&A generation',
                '/translate': 'Text translation',
                '/tts': 'Text-to-speech',
                '/info': 'Service information'
            },
            'supported_languages': {
                'translation': ['fr', 'ar', 'en', 'es', 'de'],
                'tts': ['fr', 'ar', 'en']
            },
            'summary_styles': ['chapter_blinkist', 'two_pages', 'one_paragraph'],
            'gpu_available': summarization_pipeline.device.type == 'cuda' if hasattr(summarization_pipeline, 'device') else False
        }
        
        return jsonify(info), 200
        
    except Exception as e:
        logger.error(f"Info endpoint failed: {e}")
        return jsonify({
            'error': 'Failed to get service info',
            'message': str(e)
        }), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting ML service on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
