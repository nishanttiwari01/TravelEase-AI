"""
Flickr8k Image Captioning - CNN (VGG16) + RNN (LSTM)
Single-file pipeline: data load -> preprocess -> feature extraction -> train -> evaluate -> inference

How to use:
1) Download Flickr8k images and token file:
   - Images zip:  https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip
   - Captions zip: https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip
2) Extract into your project folder:
   - images/           <- all .jpg files
   - Flickr8k.token.txt
   - main.py           <- this file
3) Install dependencies:
   pip install tensorflow pillow numpy matplotlib nltk rouge-score tqdm
4) Run:
   python main.py
"""

import os
import json
import re
import random
import string
from collections import Counter, defaultdict
from tqdm import tqdm

import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Embedding, LSTM, Dropout, add
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

import nltk
from rouge_score import rouge_scorer

# ensure punkt for tokenization
nltk.download('punkt')

# ---------------------------
# CONFIG
# ---------------------------
IMAGES_DIR = "images"                  # folder with Flickr8k images
CAPTIONS_FILE = "Flickr8k.token.txt"   # Flickr8k token file
FEATURES_CACHE = "features.npy"        # cached features (numpy array)
FEATURES_MAP = "features_map.json"     # mapping image -> index in cached features
TOKENIZER_JSON = "tokenizer.json"
MODEL_BEST = "model_best.h5"
MODEL_FINAL = "model_final.h5"

EMBEDDING_DIM = 256
LSTM_UNITS = 256
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 1e-4

MIN_WORD_FREQ = 5   # threshold to remove rare words (tune)
MAX_VOCAB = None    # set to int to limit vocab size (optional)
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# ---------------------------
# UTIL: load flickr8k captions
# ---------------------------
def load_captions_file_flickr8k(filepath):
    """
    Parses Flickr8k.token.txt format:
    1000268201_693b08cb0e.jpg#0    A child in a pink dress is climbing up a set of stairs in an entry way .
    Returns dict: {image_filename: [caption1, caption2, ...]}
    """
    captions = defaultdict(list)
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Flickr8k.token.txt uses a tab or multiple spaces; split on '\t' or first whitespace
            if '\t' in line:
                img_and_id, cap = line.split('\t', 1)
            else:
                img_and_id, cap = line.split(' ', 1)
            img_name = img_and_id.split('#')[0]
            captions[img_name].append(cap.strip())
    return captions

# ---------------------------
# PREPROCESS CAPTIONS
# ---------------------------
def clean_caption(caption):
    """
    Lowercase, remove punctuation, normalize spaces, add startseq/endseq
    """
    caption = caption.lower()
    # remove punctuation (keep alphanumeric and spaces)
    caption = re.sub(r'[^a-z0-9\s]', '', caption)
    caption = re.sub(r'\s+', ' ', caption).strip()
    return f"startseq {caption} endseq"

def preprocess_captions_dict(captions):
    cleaned = {}
    for img, caps in captions.items():
        cleaned_caps = [clean_caption(c) for c in caps if c.strip()]
        if cleaned_caps:
            cleaned[img] = cleaned_caps
    return cleaned

# ---------------------------
# TOKENIZER & VOCAB
# ---------------------------
def build_tokenizer(captions_dict, min_word_freq=MIN_WORD_FREQ, max_vocab=MAX_VOCAB):
    """
    Filters rare words, fits a Keras Tokenizer on filtered captions.
    Returns (tokenizer, filtered_captions, vocab_size)
    """
    word_counts = Counter()
    for caps in captions_dict.values():
        for c in caps:
            for w in c.split():
                word_counts[w] += 1

    # allowed words = those >= min_word_freq (but always include startseq/endseq)
    allowed = set([w for w,cnt in word_counts.items() if cnt >= min_word_freq])
    allowed.update(['startseq', 'endseq'])

    filtered = {}
    for img, caps in captions_dict.items():
        new_caps = []
        for c in caps:
            tokens = [w for w in c.split() if w in allowed]
            if len(tokens) >= 2:  # at least startseq + endseq
                new_caps.append(' '.join(tokens))
        if new_caps:
            filtered[img] = new_caps

    # fit tokenizer
    all_caps = []
    for caps in filtered.values():
        all_caps.extend(caps)
    tokenizer = Tokenizer(num_words=max_vocab, filters='')  # we already cleaned punctuation
    tokenizer.fit_on_texts(all_caps)
    vocab_size = len(tokenizer.word_index) + 1
    return tokenizer, filtered, vocab_size

def save_tokenizer(tokenizer, path=TOKENIZER_JSON):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(tokenizer.to_json())
    print("Saved tokenizer to", path)

def load_tokenizer(path=TOKENIZER_JSON):
    with open(path, 'r', encoding='utf-8') as f:
        data = f.read()
    return tokenizer_from_json(data)

# ---------------------------
# IMAGE FEATURE EXTRACTION (VGG16)
# ---------------------------
def extract_features_vgg16(images_dir, image_list, cache_features=FEATURES_CACHE, cache_map=FEATURES_MAP, force=False):
    """
    Extract 512-d average-pooled VGG16 features for each image.
    Saves features and mapping to disk to avoid re-extraction.
    """
    if os.path.exists(cache_features) and os.path.exists(cache_map) and not force:
        print("Loading cached features...")
        features = np.load(cache_features, allow_pickle=True)
        with open(cache_map, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        return features, mapping

    print("Extracting VGG16 features (this may take a while)...")
    vgg = VGG16(weights='imagenet', include_top=False, pooling='avg')
    features_list = []
    mapping = {}
    idx = 0
    for img_name in tqdm(image_list):
        img_path = os.path.join(images_dir, img_name)
        if not os.path.exists(img_path):
            # skip missing image files
            print(f"Warning: missing image {img_path}; skipping")
            continue
        img = Image.open(img_path).convert('RGB')
        img = img.resize((224,224))
        arr = np.asarray(img, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        feat = vgg.predict(arr, verbose=0)  # shape (1,512)
        features_list.append(feat.flatten())
        mapping[img_name] = idx
        idx += 1

    features = np.array(features_list)
    np.save(cache_features, features)
    with open(cache_map, 'w', encoding='utf-8') as f:
        json.dump(mapping, f)
    print("Saved features and mapping.")
    return features, mapping

# ---------------------------
# HELPERS: sequences & generator
# ---------------------------
def max_caption_length(captions_dict):
    m = 0
    for caps in captions_dict.values():
        for c in caps:
            m = max(m, len(c.split()))
    return m

def create_sequences_for_desc(tokenizer, desc, photo_feat, max_length):
    """
    For one description string, create (in_seq, out_word) pairs.
    """
    seq = tokenizer.texts_to_sequences([desc])[0]
    X1, X2, y = [], [], []
    for i in range(1, len(seq)):
        in_seq, out_seq = seq[:i], seq[i]
        in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
        X1.append(photo_feat)
        X2.append(in_seq)
        y.append(out_seq)
    return X1, X2, y

def data_generator(descriptions, photos_features, photo_map, tokenizer, max_length, batch_size=BATCH_SIZE):
    """
    Yields batches: ([image_features, in_seq], out_word_int)
    descriptions: dict {img_name: [captions]}
    """
    image_keys = list(descriptions.keys())
    while True:
        random.shuffle(image_keys)
        X1_batch, X2_batch, y_batch = [], [], []
        for img_name in image_keys:
            if img_name not in photo_map:
                continue
            feat = photos_features[photo_map[img_name]]
            for desc in descriptions[img_name]:
                ins1, ins2, outs = create_sequences_for_desc(tokenizer, desc, feat, max_length)
                X1_batch.extend(ins1); X2_batch.extend(ins2); y_batch.extend(outs)
                # yield full batches when enough samples accumulated
                while len(X1_batch) >= batch_size:
                    X1_arr = np.array(X1_batch[:batch_size])
                    X2_arr = np.array(X2_batch[:batch_size])
                    y_arr = np.array(y_batch[:batch_size])
                    X1_batch = X1_batch[batch_size:]
                    X2_batch = X2_batch[batch_size:]
                    y_batch = y_batch[batch_size:]
                    yield [X1_arr, X2_arr], y_arr
        # After iterating all images, if remaining items < batch_size we still yield them as final small batch
        if len(X1_batch) > 0:
            X1_arr = np.array(X1_batch)
            X2_arr = np.array(X2_batch)
            y_arr = np.array(y_batch)
            yield [X1_arr, X2_arr], y_arr

# ---------------------------
# MODEL
# ---------------------------
def define_model(feature_dim, max_length, vocab_size, embedding_dim=EMBEDDING_DIM, lstm_units=LSTM_UNITS):
    # image features input
    inputs1 = Input(shape=(feature_dim,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(lstm_units, activation='relu')(fe1)   # project to LSTM units size

    # sequence input
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, embedding_dim, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(lstm_units)(se2)

    # combine
    decoder = add([fe2, se3])
    decoder = Dense(lstm_units, activation='relu')(decoder)
    outputs = Dense(vocab_size, activation='softmax')(decoder)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    opt = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(loss='sparse_categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
    model.summary()
    return model

# ---------------------------
# INFERENCE: generate caption greedy
# ---------------------------
def generate_caption_greedy(model, tokenizer, photo_feature, max_length):
    in_text = 'startseq'
    for _ in range(max_length):
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_length)
        yhat = model.predict([photo_feature.reshape(1, -1), seq], verbose=0)
        yhat_idx = int(np.argmax(yhat[0]))
        word = tokenizer.index_word.get(yhat_idx, None)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'endseq':
            break
    result = in_text.split()
    result = [w for w in result if w not in ('startseq', 'endseq')]
    return ' '.join(result)

# ---------------------------
# EVALUATION: BLEU & ROUGE-L
# ---------------------------
def evaluate_model(model, tokenizer, descriptions, photos_features, photo_map, max_length, n_samples=None):
    refs_list = []
    hyps_list = []
    rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_scores = []

    keys = list(descriptions.keys())
    if n_samples:
        keys = keys[:n_samples]

    for img_name in tqdm(keys, desc="Evaluating"):
        if img_name not in photo_map:
            continue
        feat = photos_features[photo_map[img_name]]
        gen = generate_caption_greedy(model, tokenizer, feat, max_length)
        # prepare references (list of token lists)
        refs = [nltk.word_tokenize(c.replace('startseq ', '').replace(' endseq','')) for c in descriptions[img_name]]
        hyp_tokens = nltk.word_tokenize(gen)
        refs_list.append(refs)
        hyps_list.append(hyp_tokens)
        # Rouge: use first reference (or average)
        ref_text = ' '.join(refs[0])
        score = rouge.score(ref_text, gen)
        rouge_scores.append(score['rougeL'].fmeasure)

    # BLEU scores
    bleu1 = nltk.translate.bleu_score.corpus_bleu(refs_list, hyps_list, weights=(1.0,0,0,0)) if hyps_list else 0.0
    bleu2 = nltk.translate.bleu_score.corpus_bleu(refs_list, hyps_list, weights=(0.5,0.5,0,0)) if hyps_list else 0.0
    bleu3 = nltk.translate.bleu_score.corpus_bleu(refs_list, hyps_list, weights=(0.33,0.33,0.33,0)) if hyps_list else 0.0
    bleu4 = nltk.translate.bleu_score.corpus_bleu(refs_list, hyps_list, weights=(0.25,0.25,0.25,0.25)) if hyps_list else 0.0
    rouge_avg = float(np.mean(rouge_scores)) if rouge_scores else 0.0

    return {'bleu1': bleu1, 'bleu2': bleu2, 'bleu3': bleu3, 'bleu4': bleu4, 'rougeL': rouge_avg}

# ---------------------------
# TRAIN / MAIN
# ---------------------------
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    # 1) check dataset files
    if not os.path.exists(CAPTIONS_FILE):
        raise FileNotFoundError(f"Captions file not found: {CAPTIONS_FILE}. Please download Flickr8k token file and place as {CAPTIONS_FILE}")
    if not os.path.isdir(IMAGES_DIR):
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}. Please download Flickr8k images into the folder {IMAGES_DIR}")

    # 2) load captions
    raw_captions = load_captions_file_flickr8k(CAPTIONS_FILE)
    print(f"Loaded captions for {len(raw_captions)} image files.")

    # 3) preprocess captions
    captions_clean = preprocess_captions_dict(raw_captions)
    print(f"After cleaning, {len(captions_clean)} images have captions (some may be dropped due to cleaning).")

    # 4) build tokenizer & filter rare words
    tokenizer, captions_filtered, vocab_size = build_tokenizer(captions_clean, min_word_freq=MIN_WORD_FREQ, max_vocab=MAX_VOCAB)
    print("Vocab size (including start/end):", vocab_size)
    save_tokenizer(tokenizer)

    # 5) split train/val
    img_keys = list(captions_filtered.keys())
    random.shuffle(img_keys)
    split_idx = int(len(img_keys)*(1-VAL_SPLIT))
    train_keys = img_keys[:split_idx]
    val_keys = img_keys[split_idx:]
    train_descriptions = {k: captions_filtered[k] for k in train_keys}
    val_descriptions = {k: captions_filtered[k] for k in val_keys}
    print(f"Train images: {len(train_keys)}, Val images: {len(val_keys)}")

    # 6) extract or load image features (only for images in captions_filtered)
    all_needed_images = list(captions_filtered.keys())
    features, mapping = extract_features_vgg16(IMAGES_DIR, all_needed_images)
    feature_dim = features.shape[1]
    print("Feature dimension:", feature_dim)

    # 7) determine max caption length
    max_len = max_caption_length(captions_filtered)
    print("Max caption length (tokens):", max_len)

    # 8) define model
    model = define_model(feature_dim, max_len, vocab_size)
    # callbacks
    checkpoint = ModelCheckpoint(MODEL_BEST, monitor='val_loss', verbose=1, save_best_only=True, mode='min')
    early = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # 9) prepare generators & compute steps
    # compute number of training samples
    def total_samples(descriptions, tokenizer):
        tot = 0
        for caps in descriptions.values():
            for c in caps:
                seq = tokenizer.texts_to_sequences([c])[0]
                tot += max(0, len(seq)-1)
        return tot

    train_samples = total_samples(train_descriptions, tokenizer)
    val_samples = total_samples(val_descriptions, tokenizer)
    steps_per_epoch = max(1, train_samples // BATCH_SIZE)
    val_steps = max(1, val_samples // BATCH_SIZE)
    print("Train samples:", train_samples, "Steps/epoch:", steps_per_epoch)
    print("Val samples:", val_samples, "Val steps:", val_steps)

    train_gen = data_generator(train_descriptions, features, mapping, tokenizer, max_len, BATCH_SIZE)
    val_gen = data_generator(val_descriptions, features, mapping, tokenizer, max_len, BATCH_SIZE)

    # 10) train
    model.fit(train_gen,
              epochs=EPOCHS,
              steps_per_epoch=steps_per_epoch,
              validation_data=val_gen,
              validation_steps=val_steps,
              callbacks=[checkpoint, early])

    # 11) save final model
    model.save(MODEL_FINAL)
    print("Saved final model to", MODEL_FINAL)

    # 12) evaluate on a subset of validation (or full val set)
    metrics = evaluate_model(model, tokenizer, val_descriptions, features, mapping, max_len, n_samples=200)
    print("Evaluation results:", metrics)

    # 13) demo generation for a few validation images
    print("\nDemo generated captions (val samples):")
    i = 0
    for img_name in list(val_descriptions.keys())[:8]:
        if img_name not in mapping:
            continue
        feat = features[mapping[img_name]]
        caption = generate_caption_greedy(model, tokenizer, feat, max_len)
        print(f"{img_name}: {caption}")
        i += 1
        if i >= 8:
            break

if __name__ == "__main__":
    main()
