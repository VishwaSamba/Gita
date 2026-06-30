import os
import re
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "bhagavad_gita.txt")
persistent_directory = os.path.join(current_dir, "db", "chroma_db_gita")


# ── Parser ────────────────────────────────────────────────────
def extract_krishna_chunks(text):
    """
    Parses the Edwin Arnold Bhagavad Gita (bhagavad_gita.txt).
    Splits by speaker blocks and extracts only Krishna's words.
    Tracks current chapter using Roman numeral headings.
    """

    roman_map = {
        "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5,
        "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10,
        "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
        "XVI": 16, "XVII": 17, "XVIII": 18
    }

    chunks = []
    lines = text.splitlines()

    current_chapter = None
    current_chapter_title = ""
    current_speaker = None
    current_block = []
    block_count = 0

    # Chapter title lookup — hardcoded from the book
    chapter_titles = {
        1: "The Distress of Arjuna",
        2: "The Book of Doctrines",
        3: "Virtue in Work",
        4: "The Religion of Knowledge",
        5: "Religion of Renouncing Works",
        6: "Religion by Self-Restraint",
        7: "Religion by Discernment",
        8: "Religion by Service of the Supreme",
        9: "Religion by the Kingly Knowledge and Mystery",
        10: "Religion by the Heavenly Perfections",
        11: "The Manifesting of the One and Manifold",
        12: "Religion of Faith",
        13: "Religion by Separation of Matter and Spirit",
        14: "Religion by Separation from the Qualities",
        15: "Religion by Attaining the Supreme",
        16: "The Separateness of the Divine and Undivine",
        17: "Religion by the Threefold Faith",
        18: "Religion by Deliverance and Renunciation",
    }

    def save_block():
        nonlocal block_count
        if current_speaker == "Krishna" and current_block:
            content = " ".join(current_block).strip()
            # Skip very short blocks
            if len(content) > 80:
                block_count += 1
                chapter_num = current_chapter if current_chapter else "?"
                title = chapter_titles.get(current_chapter, "")
                chunks.append(Document(
                    page_content=(
                        f"[Chapter {chapter_num} - {title}]\n"
                        f"Krishna speaks:\n{content}"
                    ),
                    metadata={
                        "speaker": "Krishna",
                        "chapter": chapter_num,
                        "chapter_title": title,
                        "block_id": block_count,
                        "source": "Bhagavad Gita (Edwin Arnold)"
                    }
                ))

    for line in lines:
        stripped = line.strip()

        if not stripped:
            continue

        # ── Detect chapter heading e.g. "CHAPTER II" ──────────
        chapter_match = re.match(
            r'^CHAPTER\s+(I{1,3}|IV|VI{0,3}|IX|XI{0,3}|XIV|XV|XVI{0,3}|XVIII?)$',
            stripped
        )
        if chapter_match:
            save_block()
            current_block = []
            current_speaker = None
            roman = chapter_match.group(1)
            current_chapter = roman_map.get(roman, roman)
            current_chapter_title = chapter_titles.get(current_chapter, "")
            continue

        # ── Detect speaker label e.g. "Krishna." ──────────────
        # Handles both "Krishna." and "Krishna" on its own line
        speaker_match = re.match(
            r'^(Krishna|Arjuna|Sanjaya|Dhritirashtra)\.?$',
            stripped
        )
        if speaker_match:
            save_block()
            current_block = []
            current_speaker = speaker_match.group(1)
            continue

        # ── Accumulate lines for current speaker ───────────────
        if current_speaker:
            # Skip chapter end markers
            if stripped.startswith("HERE ENDETH"):
                save_block()
                current_block = []
                current_speaker = None
                continue
            current_block.append(stripped)

    # Save the very last block
    save_block()

    return chunks


# ── Main ──────────────────────────────────────────────────────
if not os.path.exists(persistent_directory):
    print("Persistent directory does not exist. Initializing vector store...")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"The file {file_path} does not exist. Please check the path."
        )

    # Read raw text
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Extract Krishna blocks
    docs = extract_krishna_chunks(raw_text)

    print(f"\n--- Found {len(docs)} Krishna speech blocks ---")

    # Show all chunks found with chapter info
    print("\n--- All Chunks Found ---")
    for doc in docs:
        print(
            f"  Block {doc.metadata['block_id']} | "
            f"Chapter {doc.metadata['chapter']} - "
            f"{doc.metadata['chapter_title']} | "
            f"Length: {len(doc.page_content)} chars"
        )

    # Show sample chunk
    print("\n--- Sample Chunk ---")
    print(docs[0].page_content)
    print(f"\nMetadata: {docs[0].metadata}")

    # Create embeddings
    print("\n--- Creating embeddings ---")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    print("--- Finished creating embeddings ---")

    # Create and persist vector store
    print("\n--- Creating vector store ---")
    db = Chroma.from_documents(
        docs, embeddings, persist_directory=persistent_directory
    )
    print(f"--- Finished creating vector store with {len(docs)} chunks ---")

else:
    print("Vector store already exists.")
    print("Delete the 'db/chroma_db_gita' folder and re-run to rebuild it.")