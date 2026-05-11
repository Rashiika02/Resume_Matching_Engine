import math

# ─────────────────────────────────────────
# SKILL_ALIASES (exact as provided)
# ─────────────────────────────────────────
SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css", "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android", "firebase": "firebase",
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

# ─────────────────────────────────────────
# RESUME DATASET (original noisy data)
# ─────────────────────────────────────────
resumes = {
    "Arjun Sharma":    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",
    "Priya Nair":      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",
    "Rahul Gupta":     "Java, Spring Boot, MySql, Microservices, Docker, kubernates",
    "Sneha Patel":     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",
    "Vikram Singh":    "C++, Algoritms, Data Structure, competitive programming, python",
    "Ananya Krishnan": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",
    "Karan Mehta":     "Python, Sklearn, XGboost, feature engineering, SQL, tableau",
    "Deepika Rao":     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",
    "Aditya Kumar":    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",
    "Meera Iyer":      "python, R, statistics, ML, regression, clustering, Power-BI",
}

# ─────────────────────────────────────────
# JOB DESCRIPTIONS (required + preferred)
# ─────────────────────────────────────────
job_descriptions = {
    "JD-1 — Kakao (ML Engineer)": [
        "python", "machine learning", "deep learning", "tensorflow", "pytorch",
        "sql", "data visualization", "nlp", "bert", "feature engineering", "statistics"
    ],
    "JD-2 — Naver (Backend Engineer)": [
        "java", "spring boot", "mysql", "postgresql", "microservices",
        "docker", "kubernetes", "rest api", "ci/cd", "redis"
    ],
    "JD-3 — Line (Frontend Engineer)": [
        "javascript", "react", "vue", "typescript", "rest api", "html/css",
        "node.js", "graphql", "redux", "jest", "aws"
    ],
}

# ─────────────────────────────────────────
# STEP 1 & 2: NORMALIZE + DEDUPLICATE
# ─────────────────────────────────────────
def normalize_skills(raw_string):
    """Split on commas, lowercase, apply alias map, discard unknowns, deduplicate."""
    tokens = [t.strip().lower() for t in raw_string.split(",")]

    canonical = []
    for token in tokens:
        matched = None

        # Match multi-word phrases first
        multi_word_keys = {k: v for k, v in SKILL_ALIASES.items() if " " in k}
        for phrase, canon in multi_word_keys.items():
            if token == phrase:
                matched = canon
                break

        # Then single-token match
        if matched is None:
            if token in SKILL_ALIASES:
                matched = SKILL_ALIASES[token]

        if matched is not None:
            canonical.append(matched)
        # else: discard (not in alias map)

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for skill in canonical:
        if skill not in seen:
            seen.add(skill)
            deduped.append(skill)

    return deduped

# ─────────────────────────────────────────
# STEP 3: BUILD VOCABULARY
# ─────────────────────────────────────────
def build_vocabulary(all_normalized):
    """Sorted alphabetical vocabulary from all resume skills."""
    vocab = set()
    for skills in all_normalized.values():
        vocab.update(skills)
    return sorted(vocab)

# ─────────────────────────────────────────
# STEP 4: COMPUTE TF-IDF
# ─────────────────────────────────────────
def compute_tfidf(all_normalized, vocab):
    """
    TF  = 1 / N  (N = unique skills in that resume, after deduplication)
    IDF = ln(10 / df)  (df = number of resumes containing the skill)
    TF-IDF = TF * IDF
    """
    N_docs = len(all_normalized)  # 10

    # Precompute df for every skill in vocab
    df = {}
    for skill in vocab:
        df[skill] = sum(1 for skills in all_normalized.values() if skill in skills)

    tfidf_vectors = {}
    for candidate, skills in all_normalized.items():
        N = len(skills)  # unique skills in this resume
        vector = {}
        for skill in vocab:
            if skill in skills:
                tf = 1 / N
                idf = math.log(N_docs / df[skill])
                vector[skill] = tf * idf
            else:
                vector[skill] = 0.0
        tfidf_vectors[candidate] = vector

    return tfidf_vectors

# ─────────────────────────────────────────
# STEP 5: BUILD JD BINARY VECTORS
# ─────────────────────────────────────────
def build_jd_vector(jd_skills_raw, vocab):
    """Normalize JD skills via alias map, then create binary vector over vocab."""
    normalized_jd = set()
    for skill in jd_skills_raw:
        skill_lower = skill.strip().lower()
        if skill_lower in SKILL_ALIASES:
            normalized_jd.add(SKILL_ALIASES[skill_lower])

    return {skill: (1 if skill in normalized_jd else 0) for skill in vocab}

# ─────────────────────────────────────────
# STEP 6: COSINE SIMILARITY
# ─────────────────────────────────────────
def cosine_similarity(tfidf_vec, jd_vec, vocab):
    """Cosine(A, B) = (A · B) / (|A| × |B|)"""
    dot = sum(tfidf_vec[s] * jd_vec[s] for s in vocab)
    norm_a = math.sqrt(sum(tfidf_vec[s] ** 2 for s in vocab))
    norm_b = math.sqrt(sum(jd_vec[s] ** 2 for s in vocab))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

# Step 1+2: Normalize all resumes
all_normalized = {name: normalize_skills(raw) for name, raw in resumes.items()}

# Step 3: Build shared vocabulary
vocab = build_vocabulary(all_normalized)

# Step 4: Compute TF-IDF vectors for all resumes
tfidf_vectors = compute_tfidf(all_normalized, vocab)

# Step 5 + 6: For each JD, build binary vector, compute similarities, rank
print("=" * 60)
print("FINAL OUTPUT")
print("=" * 60)

for jd_name, jd_skills in job_descriptions.items():
    jd_vec = build_jd_vector(jd_skills, vocab)

    similarities = {}
    for candidate in resumes:
        similarities[candidate] = cosine_similarity(tfidf_vectors[candidate], jd_vec, vocab)

    # Sort: descending score, alphabetically by name for ties
    ranked = sorted(similarities.items(), key=lambda x: (-x[1], x[0]))

    top3 = ranked[:3]
    print(f"\n{jd_name}")
    print(", ".join(f"{name}({score:.2f})" for name, score in top3))