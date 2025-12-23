"""
ML service client for communicating with the Flask ML service.
"""
import os
import logging
import requests
import base64
from typing import Dict, List, Any, Optional
import time
import json

logger = logging.getLogger(__name__)


class MLServiceClient:
    """Client for communicating with the ML service."""
    
    def __init__(self, base_url: str = None, timeout: int = 300, max_retries: int = 3):
        self.base_url = base_url or os.getenv('ML_SERVICE_URL', 'http://host.docker.internal:5000')
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
    
    def _make_request(self, method: str, endpoint: str, data: Dict = None, files: Dict = None) -> Dict:
        """
        Make HTTP request to ML service with retries.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint
            data: Request data
            files: Files to upload
            
        Returns:
            Response data
        """
        url = f"{self.base_url}{endpoint}"
        
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Making {method} request to {url} (attempt {attempt + 1})")
                
                if method.upper() == 'GET':
                    response = self.session.get(url, timeout=self.timeout)
                elif method.upper() == 'POST':
                    if files:
                        response = self.session.post(url, data=data, files=files, timeout=self.timeout)
                    else:
                        headers = {'Content-Type': 'application/json'}
                        response = self.session.post(url, json=data, headers=headers, timeout=self.timeout)
                else:
                    raise ValueError(f"Unsupported HTTP method: {method}")
                
                response.raise_for_status()
                
                # Handle different content types
                content_type = response.headers.get('content-type', '').lower()
                if 'application/json' in content_type:
                    return response.json()
                else:
                    return {'content': response.content, 'status_code': response.status_code}
                
            except requests.exceptions.Timeout:
                logger.warning(f"Request timeout on attempt {attempt + 1}")
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)  # Exponential backoff
                
            except requests.exceptions.ConnectionError:
                logger.warning(f"Connection error on attempt {attempt + 1}")
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                
            except requests.exceptions.HTTPError as e:
                logger.error(f"HTTP error on attempt {attempt + 1}: {e}")
                if e.response.status_code >= 500 and attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise
                
            except Exception as e:
                logger.error(f"Unexpected error on attempt {attempt + 1}: {e}")
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
    
    def health_check(self) -> bool:
        """
        Check if ML service is healthy.
        
        Returns:
            True if service is healthy or degraded, False otherwise
        """
        try:
            response = self._make_request('POST', '/health')
            status = response.get('status')
            # Accept both 'healthy' and 'degraded' as valid states
            return status in ['healthy', 'degraded']
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    def summarize(self, text: str, style: str, max_length: int = None) -> Dict[str, Any]:
        """
        Generate summary using ML service.
        
        Args:
            text: Text to summarize
            style: Summary style (chapter_blinkist, two_pages, one_paragraph)
            max_length: Maximum length of summary
            
        Returns:
            Summary response
        """
        data = {
            'text': text,
            'style': style
        }
        
        if max_length:
            data['max_length'] = max_length
        
        try:
            response = self._make_request('POST', '/summarize', data=data)
            logger.info(f"Generated {style} summary successfully")
            return response
        except Exception as e:
            logger.error(f"Summarization failed for style {style}: {e}")
            raise
    
    def generate_qa(self, text: str, min_questions: int = 20, context: str = None) -> Dict[str, Any]:
        """
        Generate Q&A pairs using ML service.
        
        Args:
            text: Text to generate questions from
            min_questions: Minimum number of questions to generate
            context: Additional context for question generation
            
        Returns:
            Q&A response
        """
        data = {
            'text': text,
            'min_questions': min_questions
        }
        
        if context:
            data['context'] = context
        
        try:
            response = self._make_request('POST', '/qa/generate', data=data)
            logger.info(f"Generated {len(response.get('qa_pairs', []))} Q&A pairs")
            return response
        except Exception as e:
            logger.error(f"Q&A generation failed: {e}")
            raise
    
    def translate(self, texts: List[str], target_languages: List[str], source_language: str = 'en') -> Dict[str, Any]:
        """
        Translate texts using ML service.
        
        Args:
            texts: List of texts to translate
            target_languages: List of target language codes (e.g., ['fr', 'ar'])
            source_language: Source language code
            
        Returns:
            Translation response
        """
        data = {
            'texts': texts,
            'targets': target_languages,
            'source': source_language
        }
        
        try:
            response = self._make_request('POST', '/translate', data=data)
            logger.info(f"Translated {len(texts)} texts to {len(target_languages)} languages")
            return response
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            raise
    
    def text_to_speech(self, text: str, language: str = 'fr', voice: str = None) -> Dict[str, Any]:
        """
        Convert text to speech using ML service.
        
        Args:
            text: Text to convert to speech
            language: Language code (e.g., 'fr', 'ar')
            voice: Voice identifier (optional)
            
        Returns:
            TTS response with base64 encoded audio
        """
        data = {
            'text': text,
            'language': language
        }
        
        if voice:
            data['voice'] = voice
        
        try:
            response = self._make_request('POST', '/tts', data=data)
            logger.info(f"Generated TTS audio for {language}")
            return response
        except Exception as e:
            logger.error(f"TTS generation failed for language {language}: {e}")
            raise
    
    def save_audio_from_base64(self, base64_audio: str, output_path: str) -> str:
        """
        Save base64 encoded audio to file.
        
        Args:
            base64_audio: Base64 encoded audio data
            output_path: Path to save the audio file
            
        Returns:
            Path to saved audio file
        """
        try:
            # Decode base64 audio
            audio_data = base64.b64decode(base64_audio)
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save audio file
            with open(output_path, 'wb') as f:
                f.write(audio_data)
            
            logger.info(f"Saved audio to {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Failed to save audio to {output_path}: {e}")
            raise
    
    def batch_summarize_chapters(self, chapters: List[Dict], style: str = 'chapter_blinkist') -> List[Dict]:
        """
        Batch summarize multiple chapters.
        
        Args:
            chapters: List of chapter dictionaries with 'title' and 'content'
            style: Summary style
            
        Returns:
            List of chapter summaries
        """
        summaries = []
        
        for i, chapter in enumerate(chapters):
            try:
                logger.info(f"Summarizing chapter {i+1}/{len(chapters)}: {chapter.get('title', 'Untitled')}")
                
                summary_response = self.summarize(
                    text=chapter['content'],
                    style=style
                )
                
                chapter_summary = {
                    'chapter_number': i + 1,
                    'title': chapter.get('title', f'Chapter {i+1}'),
                    'original_content': chapter['content'],
                    'summary': summary_response.get('summary', ''),
                    'summary_style': style,
                    'word_count_original': len(chapter['content'].split()),
                    'word_count_summary': len(summary_response.get('summary', '').split())
                }
                
                summaries.append(chapter_summary)
                
            except Exception as e:
                logger.error(f"Failed to summarize chapter {i+1}: {e}")
                # Add error entry
                summaries.append({
                    'chapter_number': i + 1,
                    'title': chapter.get('title', f'Chapter {i+1}'),
                    'original_content': chapter['content'],
                    'summary': f"Error generating summary: {str(e)}",
                    'summary_style': style,
                    'error': str(e)
                })
        
        return summaries
    
    def process_full_book_summaries(self, full_text: str, book_title: str = None) -> Dict[str, str]:
        """
        Generate all book-level summaries.
        
        Args:
            full_text: Complete book text
            book_title: Book title for context
            
        Returns:
            Dictionary with different summary styles
        """
        summaries = {}
        
        # Add book title context if available
        context_text = full_text
        if book_title:
            context_text = f"Book Title: {book_title}\n\n{full_text}"
        
        # Generate two-page summary
        try:
            two_page_response = self.summarize(context_text, 'two_pages')
            summaries['two_pages'] = two_page_response.get('summary', '')
        except Exception as e:
            logger.error(f"Failed to generate two-page summary: {e}")
            summaries['two_pages'] = f"Error generating summary: {str(e)}"
        
        # Generate one-paragraph summary
        try:
            one_para_response = self.summarize(context_text, 'one_paragraph')
            summaries['one_paragraph'] = one_para_response.get('summary', '')
        except Exception as e:
            logger.error(f"Failed to generate one-paragraph summary: {e}")
            summaries['one_paragraph'] = f"Error generating summary: {str(e)}"
        
        return summaries


def create_ml_client() -> MLServiceClient:
    """Create and return an ML service client instance."""
    return MLServiceClient()
