"""
Text-to-Speech pipeline using Coqui TTS and gTTS fallback.
"""
import logging
import io
import tempfile
import os
from typing import Optional, Dict, Any
import subprocess
import sys

from config import Config

logger = logging.getLogger(__name__)


class TTSPipeline:
    """Pipeline for text-to-speech conversion."""
    
    def __init__(self):
        self.config = Config()
        self.engine = None
        self.fallback_engine = None
        self.coqui_available = False
        self.gtts_available = False
        
        self._setup_engines()
    
    def _setup_engines(self):
        """Setup TTS engines."""
        # Try to setup Coqui TTS first
        self._setup_coqui()
        
        # Setup gTTS as fallback
        self._setup_gtts()
        
        if not self.coqui_available and not self.gtts_available:
            logger.error("No TTS engines available")
            raise RuntimeError("Failed to initialize any TTS engine")
    
    def _setup_coqui(self):
        """Setup Coqui TTS engine."""
        try:
            import TTS
            from TTS.api import TTS
            
            # Initialize TTS with multilingual model
            model_name = self.config.TTS_MODEL
            logger.info(f"Loading Coqui TTS model: {model_name}")
            
            self.engine = TTS(model_name=model_name, progress_bar=False)
            self.coqui_available = True
            
            logger.info("Coqui TTS engine loaded successfully")
            
        except ImportError:
            logger.warning("Coqui TTS not available - will use gTTS fallback")
            self.coqui_available = False
        except Exception as e:
            logger.error(f"Failed to setup Coqui TTS: {e}")
            self.coqui_available = False
    
    def _setup_gtts(self):
        """Setup gTTS fallback engine."""
        try:
            from gtts import gTTS
            self.fallback_engine = gTTS
            self.gtts_available = True
            logger.info("gTTS fallback engine available")
            
        except ImportError:
            logger.warning("gTTS not available")
            self.gtts_available = False
    
    def generate_speech(self, text: str, language: str = 'fr', 
                       voice: Optional[str] = None) -> bytes:
        """
        Generate speech from text.
        
        Args:
            text: Text to convert to speech
            language: Language code (fr, ar, en)
            voice: Voice identifier (optional)
            
        Returns:
            Audio data as bytes
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        # Try Coqui TTS first
        if self.coqui_available and self.engine:
            try:
                return self._generate_with_coqui(text, language, voice)
            except Exception as e:
                logger.warning(f"Coqui TTS failed: {e}")
        
        # Fallback to gTTS
        if self.gtts_available and self.fallback_engine:
            try:
                return self._generate_with_gtts(text, language)
            except Exception as e:
                logger.warning(f"gTTS failed: {e}")
        
        raise RuntimeError("All TTS engines failed")
    
    def _generate_with_coqui(self, text: str, language: str, voice: Optional[str]) -> bytes:
        """Generate speech using Coqui TTS."""
        # Language mapping for Coqui TTS
        lang_map = {
            'fr': 'fr',
            'en': 'en',
            'ar': 'ar'  # May not be supported by all models
        }
        
        coqui_lang = lang_map.get(language, 'en')
        
        # Create temporary file for output
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            # Generate speech
            if hasattr(self.engine, 'tts_to_file'):
                # Newer API
                self.engine.tts_to_file(
                    text=text,
                    file_path=tmp_path,
                    speaker_wav=voice if voice else None,
                    language=coqui_lang
                )
            else:
                # Older API
                wav = self.engine.tts(text=text, language=coqui_lang)
                self.engine.save_wav(wav, tmp_path)
            
            # Read the generated audio file
            with open(tmp_path, 'rb') as f:
                audio_data = f.read()
            
            return audio_data
            
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    def _generate_with_gtts(self, text: str, language: str) -> bytes:
        """Generate speech using gTTS."""
        # Language mapping for gTTS
        lang_map = {
            'fr': 'fr',
            'en': 'en',
            'ar': 'ar'
        }
        
        gtts_lang = lang_map.get(language, 'en')
        
        # Check if language is supported
        if not self._is_gtts_language_supported(gtts_lang):
            logger.warning(f"Language {gtts_lang} not supported by gTTS, using English")
            gtts_lang = 'en'
        
        # Create gTTS object
        tts = self.fallback_engine(text=text, lang=gtts_lang, slow=False)
        
        # Generate audio to memory
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        return audio_buffer.read()
    
    def _is_gtts_language_supported(self, lang_code: str) -> bool:
        """Check if language is supported by gTTS."""
        try:
            from gtts.lang import tts_langs
            supported_langs = tts_langs()
            return lang_code in supported_langs
        except Exception as e:
            logger.warning(f"Failed to check gTTS language support: {e}")
            return lang_code in ['en', 'fr', 'ar', 'es', 'de']
    
    def get_supported_languages(self) -> Dict[str, list]:
        """Get supported languages for each engine."""
        supported = {
            'coqui': [],
            'gtts': []
        }
        
        # Coqui TTS languages
        if self.coqui_available:
            # Common languages supported by multilingual models
            supported['coqui'] = ['en', 'fr', 'es', 'de', 'it', 'pt']
        
        # gTTS languages
        if self.gtts_available:
            try:
                from gtts.lang import tts_langs
                gtts_langs_dict = tts_langs()
                supported['gtts'] = list(gtts_langs_dict.keys())
            except Exception as e:
                logger.warning(f"Failed to get gTTS languages: {e}")
                supported['gtts'] = ['en', 'fr', 'ar', 'es', 'de']
        
        return supported
    
    def get_available_voices(self, language: str = None) -> Dict[str, list]:
        """Get available voices for each engine."""
        voices = {
            'coqui': [],
            'gtts': ['default']  # gTTS doesn't have multiple voices per language
        }
        
        # Coqui TTS voices
        if self.coqui_available and self.engine:
            try:
                if hasattr(self.engine, 'speakers'):
                    voices['coqui'] = self.engine.speakers or []
                else:
                    voices['coqui'] = ['default']
            except Exception as e:
                logger.warning(f"Failed to get Coqui voices: {e}")
                voices['coqui'] = ['default']
        
        return voices
    
    def validate_input(self, text: str, language: str) -> tuple[bool, str]:
        """
        Validate TTS input parameters.
        
        Args:
            text: Text to validate
            language: Language code to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not text or not text.strip():
            return False, "Text cannot be empty"
        
        if len(text) > 5000:  # Reasonable limit for TTS
            return False, "Text too long (max 5000 characters)"
        
        supported_langs = self.get_supported_languages()
        all_supported = []
        for engine_langs in supported_langs.values():
            all_supported.extend(engine_langs)
        
        if language not in all_supported:
            return False, f"Language '{language}' not supported"
        
        return True, ""
    
    def get_engine_info(self) -> Dict[str, Any]:
        """Get information about available TTS engines."""
        return {
            'coqui_available': self.coqui_available,
            'gtts_available': self.gtts_available,
            'primary_engine': 'coqui' if self.coqui_available else 'gtts',
            'supported_languages': self.get_supported_languages(),
            'available_voices': self.get_available_voices()
        }
