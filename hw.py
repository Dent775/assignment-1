import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import re

def get_distinct_words(corpus):
    """Return sorted list of unique words in the corpus."""
    if isinstance(corpus, list):
        text = " ".join(corpus)
    else:
        text = corpus
    words = re.findall(r'\b\w+\b', text.lower())
    return sorted(list(set(words)))

def construct_co_occurrence_matrix(corpus, window_size=4):
    """Build co-occurrence matrix with given window size."""
    if isinstance(corpus, list):
        text = " ".join(corpus)
    else:
        text = corpus
    words = re.findall(r'\b\w+\b', text.lower())
    distinct_words = get_distinct_words(corpus)
    word_to_idx = {word: i for i, word in enumerate(distinct_words)}
    vocab_size = len(distinct_words)
    co_occurrence_matrix = np.zeros((vocab_size, vocab_size), dtype=int)

    for i, center_word in enumerate(words):
        if center_word not in word_to_idx:
            continue
        center_word_idx = word_to_idx[center_word]
        for j in range(max(0, i - window_size), min(len(words), i + window_size + 1)):
            if i == j:
                continue
            context_word = words[j]
            if context_word in word_to_idx:
                context_word_idx = word_to_idx[context_word]
                co_occurrence_matrix[center_word_idx, context_word_idx] += 1
    return co_occurrence_matrix, distinct_words

def perform_dimensionality_reduction(matrix, k_dimensions=2):
    """Reduce dimensions using PCA."""
    if k_dimensions > min(matrix.shape):
        k_dimensions = min(matrix.shape)
    pca = PCA(n_components=k_dimensions)
    return pca.fit_transform(matrix)

def plot_vectors_2d(vectors, word_labels, title="2D Word Embeddings"):
    """Plot 2D vectors with labels."""
    if vectors.shape[1] != 2:
        raise ValueError("Vectors must be 2-dimensional for this plotting function.")
    plt.figure(figsize=(12, 8))
    plt.scatter(vectors[:, 0], vectors[:, 1], alpha=0.7)
    for i, word in enumerate(word_labels):
        plt.annotate(word, (vectors[i, 0], vectors[i, 1]),
                     textcoords="offset points", xytext=(5, 5), ha='center', fontsize=9)
    plt.title(title)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.grid(True)
    plt.axhline(0, color='grey', linewidth=0.8)
    plt.axvline(0, color='grey', linewidth=0.8)
    plt.show()

if __name__ == "__main__":
    corpus_data = [
        "Artificial intelligence is transforming the world.",
        "Machine learning and deep learning are subsets of artificial intelligence.",
        "Natural language processing helps computers understand human language.",
        "Neural networks are inspired by the human brain.",
        "Data science combines statistics, programming, and domain knowledge.",
        "The internet connects millions of computers across the globe.",
        "Cybersecurity is essential to protect data and privacy.",
        "Cloud computing allows on-demand access to resources and storage.",
        "Mobile devices have changed how people communicate and work.",
        "Social media influences culture, politics, and business."
    ]

    print("--- Distinct Words ---")
    distinct_words_list = get_distinct_words(corpus_data)
    print(f"Distinct words: {distinct_words_list}")
    print(f"Number of distinct words: {len(distinct_words_list)}\n")

    print("--- Co-occurrence Matrix ---")
    window_size = 3
    co_matrix, vocab = construct_co_occurrence_matrix(corpus_data, window_size=window_size)
    print(f"Matrix (window={window_size}):\n{co_matrix}\n")
    print(f"Vocabulary: {vocab}\n")

    print("--- Dimensionality Reduction ---")
    k_dim = 2
    embeddings = perform_dimensionality_reduction(co_matrix, k_dimensions=k_dim)
    print(f"Shape: {embeddings.shape}")
    print(f"First 5 embeddings:\n{embeddings[:5]}\n")

    print("--- Plotting ---")
    if k_dim == 2 and len(vocab) >= 2:
        plot_vectors_2d(embeddings, vocab, title=f"2D Co-occurrence Word Embeddings (Window={window_size})")
    else:
        print("Cannot plot 2D embeddings.")
