"""
Translation pipeline using NLLB and fallback to argos-translate.
"""
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import Dict, List, Optional
import subprocess
import sys

from config import Config

logger = logging.getLogger(__name__)


class TranslationPipeline:
    """Pipeline for text translation with multiple backends."""
    
    def __init__(self):
        self.config = Config()
        self.device = self.config.get_device()
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self.fallback_available = False
        
        self._load_model()
        self._setup_fallback()
    
    def _load_model(self):
        """Load the NLLB translation model."""
        try:
            model_name = self.config.get_model_name('translation')
            logger.info(f"Loading translation model: {model_name} on {self.device}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=self.config.MODEL_CACHE_DIR
            )
            
            # Load model
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                cache_dir=self.config.MODEL_CACHE_DIR,
                torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
                device_map='auto' if self.device.type == 'cuda' else None,
                load_in_8bit=self.config.LOAD_IN_8BIT
            )
            
            if self.device.type != 'cuda':
                self.model = self.model.to(self.device)
            
            # Create pipeline
            self.pipeline = pipeline(
                "translation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device.type == 'cuda' else -1,
                torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
            )
            
            logger.info("Translation model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load translation model: {e}")
            logger.warning("Will rely on fallback translation method")
    
    def _setup_fallback(self):
        """Setup argos-translate as fallback."""
        try:
            import argostranslate.package
            import argostranslate.translate
            
            # Install language packages if needed
            self._install_argos_packages()
            
            self.fallback_available = True
            logger.info("Argos-translate fallback available")
            
        except ImportError:
            logger.warning("argos-translate not available - using basic translation fallback")
            self.fallback_available = False
        except Exception as e:
            logger.error(f"Failed to setup argos-translate: {e}")
            self.fallback_available = False
    
    def _install_argos_packages(self):
        """Install required language packages for argos-translate."""
        try:
            import argostranslate.package
            
            # Update package index
            argostranslate.package.update_package_index()
            
            # Language pairs we need
            language_pairs = [
                ('en', 'fr'),  # English to French
                ('en', 'ar'),  # English to Arabic
                ('fr', 'en'),  # French to English
                ('ar', 'en')   # Arabic to English
            ]
            
            available_packages = argostranslate.package.get_available_packages()
            
            for from_code, to_code in language_pairs:
                # Find package for this language pair
                package_to_install = next(
                    (pkg for pkg in available_packages 
                     if pkg.from_code == from_code and pkg.to_code == to_code),
                    None
                )
                
                if package_to_install:
                    try:
                        argostranslate.package.install_from_path(package_to_install.download())
                        logger.info(f"Installed translation package: {from_code} -> {to_code}")
                    except Exception as e:
                        logger.warning(f"Failed to install package {from_code}->{to_code}: {e}")
                else:
                    logger.warning(f"No package found for {from_code} -> {to_code}")
                    
        except Exception as e:
            logger.error(f"Failed to setup argos packages: {e}")
    
    def translate(self, text: str, source_lang: str = 'en', target_lang: str = 'fr') -> str:
        """
        Translate text from source to target language.
        
        Args:
            text: Text to translate
            source_lang: Source language code
            target_lang: Target language code
            
        Returns:
            Translated text
        """
        if not text or not text.strip():
            return text
        
        # Try NLLB model first
        if self.pipeline and self.model:
            try:
                return self._translate_with_nllb(text, source_lang, target_lang)
            except Exception as e:
                logger.warning(f"NLLB translation failed: {e}")
        
        # Fallback to argos-translate
        if self.fallback_available:
            try:
                return self._translate_with_argos(text, source_lang, target_lang)
            except Exception as e:
                logger.warning(f"Argos translation failed: {e}")
        
        # Last resort: return original text with error message
        logger.error(f"All translation methods failed for {source_lang}->{target_lang}")
        return f"[Translation failed: {text}]"
    
    def _translate_with_nllb(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using NLLB model."""
        # Convert language codes to NLLB format
        source_code = self.config.get_language_code(source_lang, 'nllb')
        target_code = self.config.get_language_code(target_lang, 'nllb')
        
        # Prepare input for NLLB
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        
        if self.device.type == 'cuda':
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Set target language token
        forced_bos_token_id = self.tokenizer.lang_code_to_id[target_code]
        
        # Generate translation
        with torch.no_grad():
            generated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_length=512,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
        
        # Decode translation
        translation = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        
        return translation.strip()
    
    def _translate_with_argos(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using argos-translate."""
        try:
            import argostranslate.translate
            
            # Convert language codes if needed
            lang_map = {'en': 'en', 'fr': 'fr', 'ar': 'ar'}
            source_code = lang_map.get(source_lang, source_lang)
            target_code = lang_map.get(target_lang, target_lang)
            
            # Translate
            translation = argostranslate.translate.translate(text, source_code, target_code)
            
            return translation.strip()
        except ImportError:
            # Basic fallback translation (placeholder)
            return self._basic_translation_fallback(text, source_lang, target_lang)
    
    def _basic_translation_fallback(self, text: str, source_lang: str, target_lang: str) -> str:
        """Basic translation fallback when no translation service is available."""
        # This is a placeholder - in production you might want to use a simple dictionary
        # or return the original text with a note
        if target_lang == 'fr':
            return f"[FR] {text}"
        elif target_lang == 'ar':
            return f"[AR] {text}"
        else:
            return text
    
    def batch_translate(self, texts: List[str], source_lang: str = 'en', 
                       target_lang: str = 'fr') -> List[str]:
        """
        Translate multiple texts.
        
        Args:
            texts: List of texts to translate
            source_lang: Source language code
            target_lang: Target language code
            
        Returns:
            List of translated texts
        """
        translations = []
        
        for i, text in enumerate(texts):
            try:
                logger.info(f"Translating text {i+1}/{len(texts)} to {target_lang}")
                translation = self.translate(text, source_lang, target_lang)
                translations.append(translation)
            except Exception as e:
                logger.error(f"Failed to translate text {i}: {e}")
                translations.append(f"[Translation failed: {text}]")
        
        return translations
    
    def get_supported_languages(self) -> Dict[str, List[str]]:
        """Get list of supported languages for each backend."""
        supported = {
            'nllb': [],
            'argos': []
        }
        
        # NLLB supported languages
        if self.tokenizer:
            try:
                nllb_langs = list(self.config.LANGUAGE_CODES.keys())
                supported['nllb'] = nllb_langs
            except Exception as e:
                logger.warning(f"Failed to get NLLB languages: {e}")
        
        # Argos supported languages
        if self.fallback_available:
            try:
                import argostranslate.translate
                argos_langs = argostranslate.translate.get_installed_languages()
                supported['argos'] = [lang.code for lang in argos_langs]
            except Exception as e:
                logger.warning(f"Failed to get Argos languages: {e}")
        
        return supported
    
    def is_language_supported(self, lang_code: str) -> bool:
        """Check if a language is supported by any backend."""
        supported_langs = self.get_supported_languages()
        
        for backend_langs in supported_langs.values():
            if lang_code in backend_langs:
                return True
        
        return False
