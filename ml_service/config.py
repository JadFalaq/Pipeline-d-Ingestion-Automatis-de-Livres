"""
Configuration for the ML service.
"""
import os
import torch


class Config:
    """Configuration class for ML service."""
    
    # Flask configuration
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
    DEBUG = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    # Model configuration
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Summarization models
    SUMMARIZATION_MODEL = os.environ.get('SUMMARIZATION_MODEL', 'google/flan-t5-base')
    SUMMARIZATION_MODEL_LARGE = os.environ.get('SUMMARIZATION_MODEL_LARGE', 'google/flan-t5-large')
    
    # Q&A models
    QA_MODEL = os.environ.get('QA_MODEL', 'google/flan-t5-base')
    
    # Translation models
    TRANSLATION_MODEL = os.environ.get('TRANSLATION_MODEL', 'facebook/nllb-200-distilled-600M')
    TRANSLATION_FALLBACK = os.environ.get('TRANSLATION_FALLBACK', 'argos')
    
    # TTS configuration
    TTS_ENGINE = os.environ.get('TTS_ENGINE', 'coqui')  # 'coqui' or 'gtts'
    TTS_MODEL = os.environ.get('TTS_MODEL', 'tts_models/multilingual/multi-dataset/your_tts')
    
    # Text processing
    MAX_INPUT_LENGTH = int(os.environ.get('MAX_INPUT_LENGTH', 4000))
    MAX_SUMMARY_LENGTH = int(os.environ.get('MAX_SUMMARY_LENGTH', 1000))
    
    # Language codes mapping
    LANGUAGE_CODES = {
        'en': 'eng_Latn',
        'fr': 'fra_Latn',
        'ar': 'arb_Arab',
        'es': 'spa_Latn',
        'de': 'deu_Latn'
    }
    
    # Summary style configurations
    SUMMARY_STYLES = {
        'chapter_blinkist': {
            'max_length': 300,
            'prompt_template': "Summarize this chapter in bullet points highlighting key ideas and insights:",
            'format': 'bullet_points'
        },
        'two_pages': {
            'max_length': 800,
            'prompt_template': "Write a comprehensive 2-page summary of this book content:",
            'format': 'continuous_text'
        },
        'one_paragraph': {
            'max_length': 200,
            'prompt_template': "Summarize this book in one concise paragraph:",
            'format': 'single_paragraph'
        }
    }
    
    # Model loading configuration
    MODEL_CACHE_DIR = os.environ.get('MODEL_CACHE_DIR', './models_cache')
    LOAD_IN_8BIT = os.environ.get('LOAD_IN_8BIT', 'False').lower() == 'true'
    
    @classmethod
    def get_device(cls):
        """Get the appropriate device for model loading."""
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    
    @classmethod
    def get_model_name(cls, model_type: str, prefer_large: bool = False):
        """Get model name based on type and size preference."""
        if model_type == 'summarization':
            if prefer_large and cls.DEVICE == 'cuda':
                return cls.SUMMARIZATION_MODEL_LARGE
            return cls.SUMMARIZATION_MODEL
        elif model_type == 'qa':
            return cls.QA_MODEL
        elif model_type == 'translation':
            return cls.TRANSLATION_MODEL
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @classmethod
    def get_language_code(cls, lang: str, model_type: str = 'nllb'):
        """Get language code for specific model type."""
        if model_type == 'nllb':
            return cls.LANGUAGE_CODES.get(lang, lang)
        return lang
