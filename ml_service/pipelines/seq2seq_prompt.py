"""
Sequence-to-sequence models for summarization and Q&A generation.
"""
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import List, Dict, Any, Optional
import re
import random

from config import Config

logger = logging.getLogger(__name__)


class SummarizationPipeline:
    """Pipeline for text summarization using T5-based models."""
    
    def __init__(self):
        self.config = Config()
        self.device = self.config.get_device()
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the summarization model."""
        try:
            model_name = self.config.get_model_name('summarization', prefer_large=True)
            logger.info(f"Loading summarization model: {model_name} on {self.device}")
            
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
            
            # Create pipeline (don't specify device when using accelerate)
            self.pipeline = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
            )
            
            logger.info("Summarization model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load summarization model: {e}")
            # Fallback to CPU model
            try:
                logger.info("Attempting fallback to base model on CPU")
                model_name = self.config.SUMMARIZATION_MODEL
                self.device = torch.device('cpu')
                
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                self.model = self.model.to(self.device)
                
                self.pipeline = pipeline(
                    "text2text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    device=-1
                )
                
                logger.info("Fallback model loaded successfully")
                
            except Exception as e2:
                logger.error(f"Fallback model loading failed: {e2}")
                raise
    
    def generate_summary(self, text: str, style: str, max_length: Optional[int] = None) -> str:
        """
        Generate summary for given text and style.
        
        Args:
            text: Input text to summarize
            style: Summary style (chapter_blinkist, two_pages, one_paragraph)
            max_length: Maximum length of summary
            
        Returns:
            Generated summary
        """
        if not self.pipeline:
            raise RuntimeError("Summarization pipeline not initialized")
        
        style_config = self.config.SUMMARY_STYLES.get(style, self.config.SUMMARY_STYLES['one_paragraph'])
        
        # Use provided max_length or style default
        target_length = max_length or style_config['max_length']
        
        # Create prompt based on style
        prompt_template = style_config['prompt_template']
        prompt = f"{prompt_template}\n\nText: {text}\n\nSummary:"
        
        try:
            # Generate summary
            result = self.pipeline(
                prompt,
                max_length=target_length + 50,  # Add buffer
                min_length=min(50, target_length // 4),
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                no_repeat_ngram_size=3,
                early_stopping=True
            )
            
            summary = result[0]['generated_text']
            
            # Post-process based on style
            if style == 'chapter_blinkist':
                summary = self._format_bullet_points(summary)
            elif style == 'one_paragraph':
                summary = self._format_single_paragraph(summary)
            
            # Ensure summary doesn't exceed max length
            if len(summary) > target_length:
                summary = self._truncate_summary(summary, target_length)
            
            return summary.strip()
            
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return f"Error generating summary: {str(e)}"
    
    def _format_bullet_points(self, text: str) -> str:
        """Format text as bullet points."""
        # Split into sentences and create bullet points
        sentences = re.split(r'[.!?]+', text)
        bullet_points = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 10:
                if not sentence.startswith('•'):
                    sentence = f"• {sentence}"
                bullet_points.append(sentence)
        
        return '\n'.join(bullet_points)
    
    def _format_single_paragraph(self, text: str) -> str:
        """Format text as a single paragraph."""
        # Remove line breaks and extra spaces
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _truncate_summary(self, summary: str, max_length: int) -> str:
        """Truncate summary to max length while preserving sentence boundaries."""
        if len(summary) <= max_length:
            return summary
        
        # Find last complete sentence within limit
        truncated = summary[:max_length]
        last_period = truncated.rfind('.')
        last_exclamation = truncated.rfind('!')
        last_question = truncated.rfind('?')
        
        last_sentence_end = max(last_period, last_exclamation, last_question)
        
        if last_sentence_end > max_length * 0.7:  # At least 70% of target length
            return summary[:last_sentence_end + 1]
        else:
            return summary[:max_length].rsplit(' ', 1)[0] + '...'


class QAPipeline:
    """Pipeline for Q&A generation using T5-based models."""
    
    def __init__(self):
        self.config = Config()
        self.device = self.config.get_device()
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the Q&A model."""
        try:
            model_name = self.config.get_model_name('qa')
            logger.info(f"Loading Q&A model: {model_name} on {self.device}")
            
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
            
            # Create pipeline (don't specify device when using accelerate)
            self.pipeline = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
            )
            
            logger.info("Q&A model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load Q&A model: {e}")
            raise
    
    def generate_qa_pairs(self, text: str, num_questions: int = 5, context: str = None) -> List[Dict[str, str]]:
        """
        Generate Q&A pairs from text.
        
        Args:
            text: Input text to generate questions from
            num_questions: Number of questions to generate
            context: Optional context for question generation
            
        Returns:
            List of Q&A pairs
        """
        if not self.pipeline:
            raise RuntimeError("Q&A pipeline not initialized")
        
        qa_pairs = []
        
        # Generate questions first
        questions = self._generate_questions(text, num_questions, context)
        
        # Generate answers for each question
        for question in questions:
            answer = self._generate_answer(question, text)
            qa_pairs.append({
                'question': question,
                'answer': answer
            })
        
        return qa_pairs
    
    def _generate_questions(self, text: str, num_questions: int, context: str = None) -> List[str]:
        """Generate questions from text."""
        questions = []
        
        # Question generation prompts
        question_prompts = [
            f"Generate a question about the main idea of this text: {text}",
            f"What question would test understanding of this content: {text}",
            f"Create a question about key details in: {text}",
            f"Generate a question about the implications of: {text}",
            f"What question would explore the significance of: {text}"
        ]
        
        if context:
            question_prompts.append(f"Generate a question about {context} based on: {text}")
        
        # Generate questions using different prompts
        for i in range(num_questions):
            try:
                prompt = question_prompts[i % len(question_prompts)]
                
                result = self.pipeline(
                    prompt,
                    max_length=100,
                    min_length=10,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    no_repeat_ngram_size=2
                )
                
                question = result[0]['generated_text'].strip()
                
                # Clean up question
                question = self._clean_question(question)
                
                if question and question not in questions:
                    questions.append(question)
                
            except Exception as e:
                logger.warning(f"Failed to generate question {i}: {e}")
                # Fallback question
                questions.append(f"What is the main point discussed in this text?")
        
        return questions[:num_questions]
    
    def _generate_answer(self, question: str, context: str) -> str:
        """Generate answer for a question given context."""
        try:
            prompt = f"Answer this question based on the context.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
            
            result = self.pipeline(
                prompt,
                max_length=200,
                min_length=20,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                no_repeat_ngram_size=2
            )
            
            answer = result[0]['generated_text'].strip()
            return self._clean_answer(answer)
            
        except Exception as e:
            logger.warning(f"Failed to generate answer: {e}")
            return "Unable to generate answer for this question."
    
    def _clean_question(self, question: str) -> str:
        """Clean and format question."""
        # Remove common prefixes
        prefixes_to_remove = [
            "Generate a question about",
            "What question would",
            "Create a question about",
            "Question:",
            "Q:"
        ]
        
        for prefix in prefixes_to_remove:
            if question.lower().startswith(prefix.lower()):
                question = question[len(prefix):].strip()
        
        # Ensure question ends with question mark
        if not question.endswith('?'):
            question += '?'
        
        # Capitalize first letter
        if question:
            question = question[0].upper() + question[1:]
        
        return question
    
    def _clean_answer(self, answer: str) -> str:
        """Clean and format answer."""
        # Remove common prefixes
        prefixes_to_remove = [
            "Answer:",
            "A:",
            "The answer is",
            "Based on the context,"
        ]
        
        for prefix in prefixes_to_remove:
            if answer.lower().startswith(prefix.lower()):
                answer = answer[len(prefix):].strip()
        
        # Capitalize first letter
        if answer:
            answer = answer[0].upper() + answer[1:]
        
        # Ensure proper ending punctuation
        if answer and not answer.endswith(('.', '!', '?')):
            answer += '.'
        
        return answer
