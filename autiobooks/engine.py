import subprocess
import numpy as np
import soundfile
import ebooklib
from ebooklib import epub
import torch
import io
import os
import re
from pathlib import Path
from bs4 import BeautifulSoup
from kokoro import KPipeline
from tempfile import NamedTemporaryFile, TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageTk


SAMPLE_RATE = 24000


def set_gpu_acceleration(enabled):
    if enabled:
        if torch.cuda.is_available():
            print('CUDA GPU available')
            torch.set_default_device('cuda')
        else:
            print('CUDA GPU not available. Defaulting to CPU')


def get_gpu_acceleration_available():
    return torch.cuda.is_available()


def create_pipeline(lang_code):
    """Create a KPipeline instance with proper UTF-8 encoding handling"""
    import builtins
    original_open = builtins.open
    def utf8_open(file, mode='r', *args, **kwargs):
        if 'b' not in mode and 'encoding' not in kwargs:
            kwargs['encoding'] = 'utf-8'
        return original_open(file, mode, *args, **kwargs)
    try:
        builtins.open = utf8_open
        return KPipeline(lang_code=lang_code)
    finally:
        builtins.open = original_open

def calculate_expected_audio_size(text, speed=1.0):
    """Calculate expected audio size in bytes based on text content and speed.
    This is an approximation based on average word length, speaking rate, and punctuation."""
    # Average speaking rate is about 130 words per minute (more conservative estimate)
    # Audio is 24kHz, 16-bit (2 bytes per sample)
    # Speed affects the duration inversely
    
    # Clean and normalize text
    text = text.replace('\n', ' ').replace('\r', ' ')
    words = text.split()
    num_words = len(words)
    
    if num_words == 0:
        return 0
    
    # Calculate average word length, excluding punctuation
    word_lengths = [len(word.strip('.,!?;:"\'()[]{}')) for word in words]
    avg_word_length = sum(word_lengths) / num_words
    
    # Count punctuation marks (they affect speaking time)
    punctuation = sum(1 for char in text if char in '.,!?;:')
    
    # Calculate duration in seconds
    # 130 words/minute = ~2.17 words/second at normal speed
    # Add extra time for punctuation (0.2s per punctuation mark)
    base_duration = (num_words / 2.17) / speed
    punctuation_duration = punctuation * 0.2 / speed
    total_duration = base_duration + punctuation_duration
    
    # Calculate number of samples
    # 24000 samples per second
    num_samples = int(total_duration * SAMPLE_RATE)
    
    # Calculate base size in bytes (16-bit = 2 bytes per sample)
    base_size = num_samples * 2
    
    # Add 10% safety margin for variations in speaking rate and audio processing
    safety_margin = 1.1
    
    return int(base_size * safety_margin)

def calculate_exact_audio_size(text, voice, speed, split_pattern=r'\n+'):
    """Calculate exact audio size by processing text the same way as audio generation."""
    pipeline = create_pipeline(voice[0])
    total_size = 0
    speed = float(speed)
    
    # Split text into chunks the same way as audio generation
    chunks = text.split(split_pattern)
    
    for chunk in chunks:
        if not chunk.strip():
            continue
            
        # Process each chunk to get exact size
        for gs, ps, audio in pipeline(chunk, voice=voice, speed=speed):
            # Calculate size based on audio length (16-bit = 2 bytes per sample)
            chunk_size = len(audio) * 2
            total_size += chunk_size
    
    return total_size

def gen_audio_segments(text, voice, speed, split_pattern=r'\n+'):
    # a for american or b for british etc.
    pipeline = create_pipeline(voice[0])
    audio_segments = []
    speed = float(speed)
    for gs, ps, audio in pipeline(text, voice=voice, speed=speed,
                                  split_pattern=split_pattern):
        audio_segments.append(audio)
    return audio_segments


def get_book(file_path, resized):
    """Load an EPUB book with better error handling for various EPUB formats."""
    import zipfile
    
    # First, verify the file exists and is readable
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"EPUB file not found: {file_path}")
    
    # Try to verify it's a valid ZIP file first (EPUBs are ZIP archives)
    # Use a more lenient approach - don't specify compression method
    try:
        with zipfile.ZipFile(file_path, 'r') as test_zip:
            # Check if it has the required EPUB structure
            namelist = test_zip.namelist()
            if 'META-INF/container.xml' not in namelist:
                # Try case-insensitive search
                container_found = any('container.xml' in name.lower() for name in namelist)
                if not container_found:
                    raise ValueError(
                        "File appears to be a ZIP but missing EPUB structure.\n"
                        "Expected: META-INF/container.xml\n"
                        "This may not be a valid EPUB file."
                    )
    except zipfile.BadZipFile:
        # Not a ZIP file at all - but some readers can handle non-standard formats
        raise ValueError(
            "File is not recognized as a ZIP archive (EPUB files are ZIP archives).\n"
            "Possible causes:\n"
            "- File is corrupted\n"
            "- File uses an unsupported compression format\n"
            "- File may be in a format that your EPUB reader supports but this tool cannot process\n\n"
            "Try opening the file in Calibre or another tool and re-exporting it as a standard EPUB."
        )
    except Exception as e:
        # Other ZIP-related errors
        raise ValueError(f"Error reading EPUB file as ZIP archive: {str(e)}")
    
    # Now try to read with ebooklib
    # Try with ignore_ncx option first (some EPUBs have issues with NCX files)
    try:
        book = epub.read_epub(file_path, options={'ignore_ncx': True})
    except Exception as e:
        error_msg = str(e)
        # Try without ignore_ncx if that was the issue
        if "Bad Zip file" in error_msg or "BadZipFile" in error_msg:
            raise ValueError(
                "EPUB file could not be read by ebooklib library.\n\n"
                "Possible causes:\n"
                "- Unsupported compression method\n"
                "- Corrupted ZIP structure\n"
                "- DRM-protected file\n"
                "- Non-standard EPUB format\n\n"
                "Even though your EPUB reader can open it, ebooklib (the library this tool uses) "
                "may have stricter requirements.\n\n"
                "Suggestions:\n"
                "1. Try opening the file in Calibre and re-exporting it as EPUB\n"
                "2. Check if the file is DRM-protected\n"
                "3. Try a different EPUB file to verify the tool works\n\n"
                f"Technical error: {error_msg}"
            )
        else:
            raise ValueError(f"Error reading EPUB file: {error_msg}")
    
    chapters = find_document_chapters_and_extract_texts(book)
    cover_image = get_cover_image(book, resized=resized)
    return (book, chapters, cover_image)


def is_valid_chapter(chapter):
    # Skip font files and other non-content items
    if hasattr(chapter, 'get_name'):
        name = chapter.get_name().lower()
        if any(skip_pattern in name for skip_pattern in ['font', 'image', 'css', 'stylesheet', 'toc', 'ncx']):
            return False
    
    # Accept documents (Type 9 = ITEM_DOCUMENT)
    if chapter.get_type() == ebooklib.ITEM_DOCUMENT or chapter.get_type() == 9:
        return True
    
    # Accept unknown items that are HTML content
    if chapter.get_type() == ebooklib.ITEM_UNKNOWN:
        if hasattr(chapter, 'media_type') and chapter.media_type == 'text/html':
            return True
    
    # Also accept items that have HTML content regardless of type
    if hasattr(chapter, 'media_type') and chapter.media_type in ['text/html', 'application/xhtml+xml']:
        return True
        
    # Check if the item name suggests it's a chapter (common patterns)
    if hasattr(chapter, 'get_name'):
        name = chapter.get_name().lower()
        if any(pattern in name for pattern in ['chapter', 'ch', 'part', 'section', 'page']):
            return True
    
    return False


def find_document_chapters_and_extract_texts(book):
    """Returns every chapter that is an ITEM_DOCUMENT
    and enriches each chapter with extracted_text."""
    document_chapters = []
    
    for chapter in book.get_items():
        if not is_valid_chapter(chapter):
            continue
        try:
            xml = chapter.get_body_content()
        except:
            try:
                xml = chapter.get_content()
            except:
                continue
        soup = BeautifulSoup(xml, features='lxml')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text from body, or entire document if no body
        # This avoids duplicate text from nested elements
        body = soup.find('body')
        if body:
            chapter_text = body.get_text(separator='\n', strip=True)
        else:
            chapter_text = soup.get_text(separator='\n', strip=True)
        
        # Clean up excessive whitespace
        lines = [line.strip() for line in chapter_text.split('\n') if line.strip()]
        chapter_text = '\n'.join(lines)
        
        chapter.extracted_text = chapter_text
        document_chapters.append(chapter)
    
    return document_chapters


def convert_wav_to_m4a(wav_file_path, m4a_file_path):
    subprocess.run([
        'ffmpeg',
        '-i', wav_file_path,
        '-c:a', 'aac',
        '-b:a', '64k',
        m4a_file_path
    ])


def create_m4b(wav_files, filename, cover_image_full):
    """Combine wav files into a single m4b file with chapters and cover art."""
    m4b_filename = filename.replace('.epub', '.m4b')
    
    # Create a file list for ffmpeg concat
    file_list_path = 'file_list.txt'
    with open(file_list_path, 'w') as f:
        for wav_file in wav_files:
            f.write(f"file '{wav_file}'\n")
    
    # Build ffmpeg command to combine wav files, add chapters, and cover art
    ffmpeg_cmd = [
        'ffmpeg',
        '-f', 'concat',
        '-safe', '0',
        '-i', file_list_path,
        '-i', 'chapters.txt',
        '-map_metadata', '1',
        '-c:a', 'aac',
        '-b:a', '64k',
    ]
    
    # Add cover art if available
    if cover_image_full:
        cover_path = 'cover.jpg'
        with open(cover_path, 'wb') as f:
            f.write(cover_image_full)
        ffmpeg_cmd.extend(['-i', cover_path, '-map', '0', '-map', '2', '-c:v', 'copy', '-disposition:v:0', 'attached_pic'])
    
    ffmpeg_cmd.append(m4b_filename)
    
    # Run ffmpeg
    result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
    
    # Clean up temporary files
    if Path(file_list_path).exists():
        Path(file_list_path).unlink()
    if cover_image_full and Path('cover.jpg').exists():
        Path('cover.jpg').unlink()
    
    if result.returncode != 0:
        print(f"Error creating m4b file: {result.stderr}")
        return False
    
    return True


def create_index_file(title, creator, chapter_mp3_files):
    with open("chapters.txt", "w") as f:
        f.write(f";FFMETADATA1\ntitle={title}\nartist={creator}\n\n")
        start = 0
        i = 0
        for c in chapter_mp3_files:
            duration = probe_duration(c)
            end = start + (int)(duration * 1000)
            f.write(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}" +
                    f"\ntitle=Chapter {i}\n\n")
            i += 1
            start = end


def probe_duration(file_name):
    args = ['ffprobe', '-i', file_name, '-show_entries', 'format=duration',
            '-v', 'quiet', '-of', 'default=noprint_wrappers=1:nokey=1']
    proc = subprocess.run(args, capture_output=True, text=True, check=True)
    return float(proc.stdout.strip())


def resized_image(item):
    image_data = item.get_content()
    image = Image.open(io.BytesIO(image_data))
    image.thumbnail((200, 300))
    ratio = min(200/image.width, 300/image.height)
    new_size = (int(image.width * ratio), int(image.height * ratio))
    # Resize with high-quality resampling
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    # Create new image with gray background
    background = Image.new('RGB', (200, 300), 'gray')
    # Paste resized image centered
    offset = ((200 - new_size[0])//2, (300 - new_size[1])//2)
    background.paste(resized, offset)
    return ImageTk.PhotoImage(background)


def get_cover_image(book, resized):
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_COVER:
            if resized:
                return resized_image(item)
            else:
                return item.get_content()
        if item.get_type() == ebooklib.ITEM_IMAGE:
            if 'cover' in item.get_name().lower():
                if resized:
                    return resized_image(item)
                else:
                    return item.get_content()
    return None


def convert_text_to_wav_file(text, voice, speed, filename,
                             split_pattern=r'\n\n\n'):
    if Path(filename).exists():
        Path(filename).unlink()
    audio = gen_audio_segments(text, voice, speed, split_pattern)
    if audio:
        audio = np.concatenate(audio)
        soundfile.write(filename, audio, SAMPLE_RATE)
        return True
    return False


def get_title(book):
    title_metadata = book.get_metadata('DC', 'title')
    title = title_metadata[0][0] if title_metadata else ''
    return title


def get_author(book):
    creator_metadata = book.get_metadata('DC', 'creator')
    creator = creator_metadata[0][0] if creator_metadata else ''
    return creator
