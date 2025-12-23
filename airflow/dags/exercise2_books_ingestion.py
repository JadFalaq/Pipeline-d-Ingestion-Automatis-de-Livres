"""
Airflow DAG for book processing pipeline with dynamic task mapping.
"""
from datetime import datetime, timedelta
import logging
import os
from typing import Dict, List, Any

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.task_group import TaskGroup
from airflow.models import Variable

# Import custom utilities
import sys
sys.path.append('/opt/airflow/dags')

from utils.book_parser import discover_books, BookParser
from utils.io import IOManager, get_run_timestamp, create_xcom_reference, resolve_xcom_reference
from utils.ml_client import MLServiceClient, create_ml_client

logger = logging.getLogger(__name__)

# DAG configuration
DEFAULT_ARGS = {
    'owner': 'book-pipeline',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    'exercise2_books_ingestion',
    default_args=DEFAULT_ARGS,
    description='Book processing pipeline with ML services',
    schedule_interval=None,  # Manual trigger
    catchup=False,
    max_active_runs=1,
    tags=['books', 'ml', 'processing']
)

# Configuration
BOOKS_DIR = '/opt/airflow/data/books'
OUTPUTS_DIR = '/opt/airflow/data/outputs'


def discover_books_task(**context) -> List[Dict]:
    """Discover books in the books directory."""
    logger.info(f"Discovering books in {BOOKS_DIR}")
    
    books = discover_books(BOOKS_DIR)
    
    if not books:
        logger.warning("No books found in the directory")
        return []
    
    logger.info(f"Found {len(books)} books: {[book['book_id'] for book in books]}")
    return books


def parse_book_task(book_info: Dict, **context) -> str:
    """Parse a single book and save structured content."""
    book_id = book_info['book_id']
    file_path = book_info['path']
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    logger.info(f"Parsing book: {book_id}")
    
    # Initialize components
    parser = BookParser()
    io_manager = IOManager(OUTPUTS_DIR)
    
    try:
        # Parse the book
        book_data = parser.parse_book(file_path)
        
        # Save parsed book data
        output_path = io_manager.get_output_file_path(book_id, run_timestamp, "book.json")
        io_manager.save_json(book_data, output_path)
        
        # Create run metadata
        metadata = {
            "original_file": file_path,
            "parsing_method": book_data.get("parsing_method"),
            "total_chapters": len(book_data.get("chapters", [])),
            "format": book_data.get("format")
        }
        io_manager.create_run_metadata(book_id, run_timestamp, metadata)
        
        logger.info(f"Successfully parsed book {book_id} with {len(book_data.get('chapters', []))} chapters")
        
        # Return XCom reference instead of large data
        return create_xcom_reference(output_path, "json")
        
    except Exception as e:
        logger.error(f"Failed to parse book {book_id}: {e}")
        raise


def summarize_chapters_task(book_ref: Dict, **context) -> str:
    """Summarize all chapters in Blinkist style."""
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    # Resolve book data from XCom reference
    io_manager = IOManager(OUTPUTS_DIR)
    book_data = resolve_xcom_reference(book_ref, io_manager)
    
    book_id = book_data['book_id']
    chapters = book_data.get('chapters', [])
    
    logger.info(f"Summarizing {len(chapters)} chapters for book {book_id}")
    
    # Initialize ML client
    ml_client = create_ml_client()
    
    # Check ML service health
    if not ml_client.health_check():
        raise Exception("ML service is not healthy")
    
    try:
        # Generate chapter summaries
        chapter_summaries = ml_client.batch_summarize_chapters(chapters, 'chapter_blinkist')
        
        # Save summaries
        output_path = io_manager.get_output_file_path(book_id, run_timestamp, "chapter_summaries.json")
        io_manager.save_json({
            "book_id": book_id,
            "total_chapters": len(chapters),
            "summaries": chapter_summaries,
            "summary_style": "chapter_blinkist"
        }, output_path)
        
        logger.info(f"Successfully summarized {len(chapter_summaries)} chapters for book {book_id}")
        
        return create_xcom_reference(output_path, "json")
        
    except Exception as e:
        logger.error(f"Failed to summarize chapters for book {book_id}: {e}")
        raise


def summarize_book_two_pages_task(book_ref: Dict, **context) -> str:
    """Generate two-page book summary."""
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    # Resolve book data
    io_manager = IOManager(OUTPUTS_DIR)
    book_data = resolve_xcom_reference(book_ref, io_manager)
    
    book_id = book_data['book_id']
    full_text = book_data.get('full_text', '')
    book_title = book_data.get('title', book_id)
    
    logger.info(f"Generating two-page summary for book {book_id}")
    
    # Initialize ML client
    ml_client = create_ml_client()
    
    try:
        # Generate summary
        summary_response = ml_client.summarize(
            text=f"Title: {book_title}\n\n{full_text}",
            style='two_pages'
        )
        
        summary_text = summary_response.get('summary', '')
        
        # Save summary
        output_path = io_manager.get_output_file_path(book_id, run_timestamp, "summary_2pages.txt")
        io_manager.save_text(summary_text, output_path)
        
        logger.info(f"Successfully generated two-page summary for book {book_id}")
        
        return create_xcom_reference(output_path, "text")
        
    except Exception as e:
        logger.error(f"Failed to generate two-page summary for book {book_id}: {e}")
        raise


def summarize_book_one_paragraph_task(book_ref: Dict, **context) -> str:
    """Generate one-paragraph book summary."""
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    # Resolve book data
    io_manager = IOManager(OUTPUTS_DIR)
    book_data = resolve_xcom_reference(book_ref, io_manager)
    
    book_id = book_data['book_id']
    full_text = book_data.get('full_text', '')
    book_title = book_data.get('title', book_id)
    
    logger.info(f"Generating one-paragraph summary for book {book_id}")
    
    # Initialize ML client
    ml_client = create_ml_client()
    
    try:
        # Generate summary
        summary_response = ml_client.summarize(
            text=f"Title: {book_title}\n\n{full_text}",
            style='one_paragraph'
        )
        
        summary_text = summary_response.get('summary', '')
        
        # Save summary
        output_path = io_manager.get_output_file_path(book_id, run_timestamp, "summary_1para.txt")
        io_manager.save_text(summary_text, output_path)
        
        logger.info(f"Successfully generated one-paragraph summary for book {book_id}")
        
        return create_xcom_reference(output_path, "text")
        
    except Exception as e:
        logger.error(f"Failed to generate one-paragraph summary for book {book_id}: {e}")
        raise


def generate_qa_task(book_ref: Dict, **context) -> str:
    """Generate Q&A pairs for the book."""
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    # Resolve book data
    io_manager = IOManager(OUTPUTS_DIR)
    book_data = resolve_xcom_reference(book_ref, io_manager)
    
    book_id = book_data['book_id']
    full_text = book_data.get('full_text', '')
    book_title = book_data.get('title', book_id)
    
    logger.info(f"Generating Q&A pairs for book {book_id}")
    
    # Initialize ML client
    ml_client = create_ml_client()
    
    try:
        # Generate Q&A
        qa_response = ml_client.generate_qa(
            text=full_text,
            min_questions=20,
            context=f"Book: {book_title}"
        )
        
        qa_data = {
            "book_id": book_id,
            "book_title": book_title,
            "total_questions": len(qa_response.get('qa_pairs', [])),
            "qa_pairs": qa_response.get('qa_pairs', [])
        }
        
        # Save Q&A
        output_path = io_manager.get_output_file_path(book_id, run_timestamp, "qa.json")
        io_manager.save_json(qa_data, output_path)
        
        logger.info(f"Successfully generated {qa_data['total_questions']} Q&A pairs for book {book_id}")
        
        return create_xcom_reference(output_path, "json")
        
    except Exception as e:
        logger.error(f"Failed to generate Q&A for book {book_id}: {e}")
        raise


def translate_all_task(book_ref: Dict, chapter_summaries_ref: Dict, 
                      two_pages_ref: Dict, one_para_ref: Dict, qa_ref: Dict, **context) -> str:
    """Translate all content to French and Arabic."""
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    # Resolve all references
    io_manager = IOManager(OUTPUTS_DIR)
    book_data = resolve_xcom_reference(book_ref, io_manager)
    chapter_summaries_data = resolve_xcom_reference(chapter_summaries_ref, io_manager)
    two_pages_summary = resolve_xcom_reference(two_pages_ref, io_manager)
    one_para_summary = resolve_xcom_reference(one_para_ref, io_manager)
    qa_data = resolve_xcom_reference(qa_ref, io_manager)
    
    book_id = book_data['book_id']
    
    logger.info(f"Translating all content for book {book_id}")
    
    # Initialize ML client
    ml_client = create_ml_client()
    
    try:
        # Prepare texts for translation
        texts_to_translate = []
        
        # Add summaries
        texts_to_translate.append(two_pages_summary)
        texts_to_translate.append(one_para_summary)
        
        # Add chapter summaries
        for summary in chapter_summaries_data.get('summaries', []):
            texts_to_translate.append(summary.get('summary', ''))
        
        # Add Q&A pairs
        for qa_pair in qa_data.get('qa_pairs', []):
            texts_to_translate.append(qa_pair.get('question', ''))
            texts_to_translate.append(qa_pair.get('answer', ''))
        
        # Filter out empty texts
        texts_to_translate = [text for text in texts_to_translate if text.strip()]
        
        # Translate to French and Arabic
        translation_response = ml_client.translate(
            texts=texts_to_translate,
            target_languages=['fr', 'ar'],
            source_language='en'
        )
        
        # Organize translations
        translations = {
            "book_id": book_id,
            "source_language": "en",
            "target_languages": ["fr", "ar"],
            "translations": translation_response.get('translations', {}),
            "summary_2pages": {
                "en": two_pages_summary,
                "fr": translation_response.get('translations', {}).get('fr', [None])[0],
                "ar": translation_response.get('translations', {}).get('ar', [None])[0]
            },
            "summary_1para": {
                "en": one_para_summary,
                "fr": translation_response.get('translations', {}).get('fr', [None])[1],
                "ar": translation_response.get('translations', {}).get('ar', [None])[1]
            }
        }
        
        # Save translations
        output_path = io_manager.get_output_file_path(book_id, run_timestamp, "translations.json")
        io_manager.save_json(translations, output_path)
        
        logger.info(f"Successfully translated content for book {book_id}")
        
        return create_xcom_reference(output_path, "json")
        
    except Exception as e:
        logger.error(f"Failed to translate content for book {book_id}: {e}")
        raise


def tts_one_paragraph_task(one_para_ref: Dict, translations_ref: Dict, **context) -> str:
    """Generate TTS audio for one-paragraph summary in French."""
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    # Resolve references
    io_manager = IOManager(OUTPUTS_DIR)
    one_para_summary = resolve_xcom_reference(one_para_ref, io_manager)
    translations_data = resolve_xcom_reference(translations_ref, io_manager)
    
    # Get book_id from translations data
    book_id = translations_data['book_id']
    
    # Get French translation of one-paragraph summary
    french_summary = translations_data.get('summary_1para', {}).get('fr', one_para_summary)
    
    logger.info(f"Generating TTS audio for book {book_id}")
    
    # Initialize ML client
    ml_client = create_ml_client()
    
    try:
        # Generate TTS
        tts_response = ml_client.text_to_speech(
            text=french_summary,
            language='fr'
        )
        
        # Save audio file
        output_path = io_manager.get_output_file_path(book_id, run_timestamp, "tts_summary_fr.wav")
        audio_path = ml_client.save_audio_from_base64(
            tts_response.get('audio_base64', ''),
            output_path
        )
        
        logger.info(f"Successfully generated TTS audio for book {book_id}")
        
        return create_xcom_reference(audio_path, "audio")
        
    except Exception as e:
        logger.error(f"Failed to generate TTS audio for book {book_id}: {e}")
        raise


def validate_outputs_task(book_ref: Dict, **context) -> Dict:
    """Validate that all expected outputs were created."""
    run_timestamp = context['dag_run'].run_id or get_run_timestamp()
    
    # Resolve book data
    io_manager = IOManager(OUTPUTS_DIR)
    book_data = resolve_xcom_reference(book_ref, io_manager)
    book_id = book_data['book_id']
    
    logger.info(f"Validating outputs for book {book_id}")
    
    # Validate output structure
    validation_results = io_manager.validate_output_structure(book_id, run_timestamp)
    
    # Log results
    missing_files = [filename for filename, exists in validation_results.items() if not exists]
    if missing_files:
        logger.warning(f"Missing files for book {book_id}: {missing_files}")
    else:
        logger.info(f"All expected files present for book {book_id}")
    
    return {
        "book_id": book_id,
        "validation_results": validation_results,
        "all_files_present": len(missing_files) == 0,
        "missing_files": missing_files
    }


# Task definitions
discover_books_op = PythonOperator(
    task_id='discover_books',
    python_callable=discover_books_task,
    dag=dag
)

# Dynamic task mapping for book processing
parse_book_op = PythonOperator.partial(
    task_id='parse_book',
    python_callable=parse_book_task,
    dag=dag
).expand(op_kwargs=discover_books_op.output.map(lambda x: {"book_info": x}))

summarize_chapters_op = PythonOperator.partial(
    task_id='summarize_chapters',
    python_callable=summarize_chapters_task,
    dag=dag
).expand(op_kwargs=parse_book_op.output.map(lambda x: {"book_ref": x}))

summarize_book_two_pages_op = PythonOperator.partial(
    task_id='summarize_book_two_pages',
    python_callable=summarize_book_two_pages_task,
    dag=dag
).expand(op_kwargs=parse_book_op.output.map(lambda x: {"book_ref": x}))

summarize_book_one_paragraph_op = PythonOperator.partial(
    task_id='summarize_book_one_paragraph',
    python_callable=summarize_book_one_paragraph_task,
    dag=dag
).expand(op_kwargs=parse_book_op.output.map(lambda x: {"book_ref": x}))

generate_qa_op = PythonOperator.partial(
    task_id='generate_qa',
    python_callable=generate_qa_task,
    dag=dag
).expand(op_kwargs=parse_book_op.output.map(lambda x: {"book_ref": x}))

# Note: translate_all requires multiple inputs, so we need to use a different approach
# We'll create a custom operator that can handle multiple mapped inputs
def create_translate_task_group():
    """Create task group for translation with proper dependencies."""
    with TaskGroup("translation_group", dag=dag) as tg:
        
        def translate_wrapper(**context):
            """Wrapper to handle multiple XCom inputs for translation."""
            task_instance = context['task_instance']
            
            # Get all the required XCom values
            book_refs = task_instance.xcom_pull(task_ids='parse_book')
            chapter_summaries_refs = task_instance.xcom_pull(task_ids='summarize_chapters')
            two_pages_refs = task_instance.xcom_pull(task_ids='summarize_book_two_pages')
            one_para_refs = task_instance.xcom_pull(task_ids='summarize_book_one_paragraph')
            qa_refs = task_instance.xcom_pull(task_ids='generate_qa')
            
            # Ensure we have lists
            if not isinstance(book_refs, list):
                book_refs = [book_refs] if book_refs else []
            if not isinstance(chapter_summaries_refs, list):
                chapter_summaries_refs = [chapter_summaries_refs] if chapter_summaries_refs else []
            if not isinstance(two_pages_refs, list):
                two_pages_refs = [two_pages_refs] if two_pages_refs else []
            if not isinstance(one_para_refs, list):
                one_para_refs = [one_para_refs] if one_para_refs else []
            if not isinstance(qa_refs, list):
                qa_refs = [qa_refs] if qa_refs else []
            
            results = []
            
            # Process each book
            for i in range(len(book_refs)):
                try:
                    result = translate_all_task(
                        book_ref=book_refs[i],
                        chapter_summaries_ref=chapter_summaries_refs[i],
                        two_pages_ref=two_pages_refs[i],
                        one_para_ref=one_para_refs[i],
                        qa_ref=qa_refs[i],
                        **context
                    )
                    results.append(result)
                except IndexError as e:
                    logger.error(f"Missing reference for book {i}: {e}")
                    raise
            
            return results
        
        translate_all_op = PythonOperator(
            task_id='translate_all',
            python_callable=translate_wrapper,
            dag=dag
        )
        
        return translate_all_op

translate_all_op = create_translate_task_group()

def create_tts_task_group():
    """Create task group for TTS with proper dependencies."""
    with TaskGroup("tts_group", dag=dag) as tg:
        
        def tts_wrapper(**context):
            """Wrapper to handle multiple XCom inputs for TTS."""
            task_instance = context['task_instance']
            
            # Get XCom values
            one_para_refs = task_instance.xcom_pull(task_ids='summarize_book_one_paragraph')
            translations_refs = task_instance.xcom_pull(task_ids='translation_group.translate_all')
            
            # Ensure we have lists
            if not isinstance(one_para_refs, list):
                one_para_refs = [one_para_refs] if one_para_refs else []
            if not isinstance(translations_refs, list):
                translations_refs = [translations_refs] if translations_refs else []
            
            results = []
            
            # Process each book
            for i in range(len(one_para_refs)):
                try:
                    result = tts_one_paragraph_task(
                        one_para_ref=one_para_refs[i],
                        translations_ref=translations_refs[i],
                        **context
                    )
                    results.append(result)
                except IndexError as e:
                    logger.error(f"Missing reference for TTS book {i}: {e}")
                    raise
            
            return results
        
        tts_op = PythonOperator(
            task_id='tts_one_paragraph',
            python_callable=tts_wrapper,
            dag=dag
        )
        
        return tts_op

tts_one_paragraph_op = create_tts_task_group()

validate_outputs_op = PythonOperator.partial(
    task_id='validate_outputs',
    python_callable=validate_outputs_task,
    dag=dag
).expand(op_kwargs=parse_book_op.output.map(lambda x: {"book_ref": x}))

# Task dependencies
discover_books_op >> parse_book_op

parse_book_op >> [
    summarize_chapters_op,
    summarize_book_two_pages_op,
    summarize_book_one_paragraph_op,
    generate_qa_op
]

[
    summarize_chapters_op,
    summarize_book_two_pages_op,
    summarize_book_one_paragraph_op,
    generate_qa_op
] >> translate_all_op

[summarize_book_one_paragraph_op, translate_all_op] >> tts_one_paragraph_op

tts_one_paragraph_op >> validate_outputs_op
