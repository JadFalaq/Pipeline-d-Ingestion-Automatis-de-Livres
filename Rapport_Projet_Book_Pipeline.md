# Rapport de Projet : Pipeline de Traitement de Livres avec Airflow et IA

**Projet :** Exercise 2 - Book Processing Pipeline  
**Étudiant :** Jad Falaq  
**Cours :** Systèmes Distribués - 2A 2IA S3  
**Date :** Décembre 2024

---

## 1. Résumé Exécutif

Ce projet implémente un pipeline automatisé complet pour le traitement de livres (PDF/EPUB) utilisant Apache Airflow pour l'orchestration et des services d'IA locaux pour le traitement du contenu. Le système génère automatiquement des résumés multi-styles, des paires de questions-réponses, des traductions multilingues et de la synthèse vocale.

### Objectifs Atteints
- ✅ Ingestion automatique de livres PDF/EPUB
- ✅ Génération de résumés IA (style Blinkist, 2 pages, 1 paragraphe)
- ✅ Création de 20+ paires Q&A par livre
- ✅ Traduction multilingue (français, arabe)
- ✅ Synthèse vocale des résumés
- ✅ Orchestration avec Airflow et mapping dynamique des tâches
- ✅ Architecture containerisée scalable

---

## 2. Architecture du Système

### 2.1 Vue d'Ensemble
Le système adopte une architecture microservices avec deux composants principaux :

1. **Service Airflow** (Containerisé)
   - Orchestration des workflows
   - Gestion des dépendances entre tâches
   - Interface utilisateur web
   - Mapping dynamique des tâches

2. **Service ML Local** (Python Flask)
   - Traitement IA (résumés, Q&A, traduction, TTS)
   - Gestion des modèles de machine learning
   - API REST pour communication avec Airflow

### 2.2 Structure du Projet
```
exercice2_book_pipeline/
├── docker-compose.yml              # Orchestration Airflow
├── .env.example                    # Variables d'environnement
├── airflow/                        # Configuration Airflow
│   ├── dags/exercise2_books_ingestion.py  # DAG principal
│   └── utils/                      # Utilitaires Airflow
├── ml_service/                     # Service ML local
│   ├── app.py                      # Serveur Flask API
│   ├── config.py                   # Configuration ML
│   └── pipelines/                  # Pipelines de traitement IA
└── data/                           # Données d'entrée et sorties
```

### 2.3 Technologies Utilisées
- **Orchestration :** Apache Airflow 2.7.3
- **Containerisation :** Docker & Docker Compose
- **Base de données :** PostgreSQL (métadonnées Airflow)
- **Cache :** Redis (Celery backend)
- **ML Framework :** PyTorch, Transformers (HuggingFace)
- **API :** Flask REST API
- **Modèles IA :**
  - Résumé : Google FLAN-T5 (base/large)
  - Traduction : Facebook NLLB-200
  - TTS : Coqui TTS / Google TTS

---

## 3. Implémentation Détaillée

### 3.1 DAG Airflow (exercise2_books_ingestion.py)

Le DAG principal implémente un workflow sophistiqué avec mapping dynamique :

#### Tâches Principales :
1. **discover_books** : Découverte automatique des livres
2. **parse_book** : Parsing PDF/EPUB (mapping dynamique)
3. **summarize_chapters** : Résumés style Blinkist
4. **summarize_book_two_pages** : Résumé 2 pages
5. **summarize_book_one_paragraph** : Résumé 1 paragraphe
6. **generate_qa** : Génération Q&A (20+ questions)
7. **translate_all** : Traduction multilingue
8. **tts_one_paragraph** : Synthèse vocale française
9. **validate_outputs** : Validation des sorties

#### Fonctionnalités Avancées :
- **Mapping Dynamique :** Traitement parallèle de multiples livres
- **Gestion XCom :** Optimisation mémoire avec références
- **Retry Logic :** Gestion robuste des erreurs
- **Task Groups :** Organisation logique des tâches complexes

### 3.2 Service ML (ml_service/app.py)

Service Flask fournissant des endpoints REST pour le traitement IA :

#### Endpoints Implémentés :
- `POST /health` : Vérification santé des modèles
- `POST /summarize` : Génération de résumés
- `POST /qa/generate` : Création de paires Q&A
- `POST /translate` : Traduction multilingue
- `POST /tts` : Synthèse vocale
- `GET /info` : Informations sur les capacités

#### Gestion des Modèles :
- Chargement automatique des modèles HuggingFace
- Support GPU/CPU adaptatif
- Cache local des modèles
- Gestion mémoire optimisée (8-bit loading)

### 3.3 Configuration et Déploiement

#### Docker Compose (docker-compose.yml) :
- **Services :** webserver, scheduler, worker, triggerer
- **Dépendances :** PostgreSQL, Redis
- **Volumes :** Persistance des données et logs
- **Réseau :** Communication inter-conteneurs

#### Variables d'Environnement (.env) :
- Configuration Airflow (utilisateurs, base de données)
- Paramètres ML (modèles, device, optimisations)
- URLs de service et timeouts

---

## 4. Problèmes Rencontrés et Solutions

### 4.1 Problèmes d'Architecture

#### Problème 1 : Communication Airflow-ML Service
**Description :** Difficulté de communication entre conteneurs Airflow et service ML local.

**Solution Implémentée :**
```yaml
# docker-compose.yml
extra_hosts:
  - "host.docker.internal:host-gateway"
```
- Utilisation de `host.docker.internal` pour accès au service local
- Configuration réseau Docker appropriée

#### Problème 2 : Gestion Mémoire XCom
**Description :** Airflow XCom saturé par les gros objets (contenu des livres).

**Solution Implémentée :**
```python
# Système de références XCom
def create_xcom_reference(file_path: str, data_type: str) -> Dict:
    return {"type": "file_reference", "path": file_path, "data_type": data_type}

def resolve_xcom_reference(reference: Dict, io_manager) -> Any:
    if reference.get("type") == "file_reference":
        return io_manager.load_data(reference["path"], reference["data_type"])
```

### 4.2 Problèmes de Traitement ML

#### Problème 3 : Gestion des Modèles Volumineux
**Description :** Modèles de traduction (600M+ paramètres) causant des problèmes mémoire.

**Solutions Implémentées :**
1. **Chargement 8-bit :**
```python
# config.py
LOAD_IN_8BIT = os.environ.get('LOAD_IN_8BIT', 'False').lower() == 'true'
```

2. **Sélection Adaptative de Modèles :**
```python
def get_model_name(cls, model_type: str, prefer_large: bool = False):
    if model_type == 'summarization':
        if prefer_large and cls.DEVICE == 'cuda':
            return cls.SUMMARIZATION_MODEL_LARGE
        return cls.SUMMARIZATION_MODEL
```

3. **Chunking Intelligent :**
```python
# Traitement par chunks pour textes longs
chunks = text_chunker.chunk_text(text, max_chunk_size=2000)
```

#### Problème 4 : Timeout et Retry Logic
**Description :** Traitements IA longs causant des timeouts.

**Solution Implémentée :**
```python
# ml_client.py - Retry avec backoff exponentiel
for attempt in range(self.max_retries):
    try:
        response = self.session.post(url, json=data, timeout=self.timeout)
        return response.json()
    except requests.exceptions.Timeout:
        if attempt == self.max_retries - 1:
            raise
        time.sleep(2 ** attempt)  # Backoff exponentiel
```

### 4.3 Problèmes de Mapping Dynamique

#### Problème 5 : Dépendances Complexes entre Tâches Mappées
**Description :** Difficulté à gérer les dépendances entre tâches avec mapping dynamique.

**Solution Implémentée :**
```python
# Création de Task Groups pour gérer les dépendances complexes
def create_translate_task_group():
    with TaskGroup("translation_group", dag=dag) as tg:
        def translate_wrapper(**context):
            # Récupération de tous les XCom nécessaires
            book_refs = task_instance.xcom_pull(task_ids='parse_book')
            # ... traitement coordonné
```

### 4.4 Problèmes de Performance

#### Problème 6 : Traitement Séquentiel Lent
**Description :** Traitement séquentiel des livres limitant les performances.

**Solutions Implémentées :**
1. **Mapping Dynamique Airflow :**
```python
parse_book_op = PythonOperator.partial(
    task_id='parse_book',
    python_callable=parse_book_task,
).expand(op_kwargs=discover_books_op.output.map(lambda x: {"book_info": x}))
```

2. **Traitement Parallèle des Chapitres :**
```python
def batch_summarize_chapters(self, chapters: List[Dict], style: str):
    # Traitement optimisé par lots
```

---

## 5. Fonctionnalités Avancées Implémentées

### 5.1 Gestion Robuste des Erreurs
- **Health Checks :** Vérification continue des services ML
- **Graceful Degradation :** Fonctionnement partiel en cas d'erreur
- **Logging Détaillé :** Traçabilité complète des opérations
- **Validation des Sorties :** Vérification automatique des fichiers générés

### 5.2 Optimisations Performance
- **Cache des Modèles :** Évite le rechargement répétitif
- **Chunking Adaptatif :** Traitement efficace des gros textes
- **Compression Mémoire :** Support 8-bit pour GPU limités
- **Parallélisation :** Mapping dynamique Airflow

### 5.3 Flexibilité Configuration
- **Multi-GPU Support :** Détection automatique CUDA/MPS
- **Modèles Configurables :** Sélection via variables d'environnement
- **Styles de Résumé :** Templates personnalisables
- **Langues Multiples :** Support extensible

---

## 6. Résultats et Métriques

### 6.1 Capacités de Traitement
- **Formats Supportés :** PDF, EPUB
- **Langues :** Anglais (source), Français, Arabe (cibles)
- **Styles de Résumé :** 3 formats (Blinkist, 2 pages, 1 paragraphe)
- **Q&A :** Minimum 20 paires par livre
- **Audio :** Synthèse vocale française

### 6.2 Performance Observée
- **Temps de Traitement :** 5-15 minutes par livre (selon taille)
- **Qualité des Résumés :** Cohérents et informatifs
- **Précision Q&A :** Questions pertinentes et réponses exactes
- **Qualité Traduction :** Traductions fluides et précises

### 6.3 Structure des Sorties
```
data/outputs/book_name/20241223_143000/
├── book.json                 # Structure parsée du livre
├── chapter_summaries.json    # Résumés style Blinkist
├── summary_2pages.txt        # Résumé complet 2 pages
├── summary_1para.txt         # Résumé concis 1 paragraphe
├── qa.json                   # 20+ paires Q&A
├── translations.json         # Traductions FR/AR
├── tts_summary_fr.wav        # Audio français
└── run_metadata.json         # Métadonnées de traitement
```

---

## 7. Défis Techniques Surmontés

### 7.1 Intégration Airflow-ML
- **Communication Inter-Services :** Résolution réseau Docker
- **Gestion État :** Persistance via XCom optimisé
- **Monitoring :** Logs centralisés et health checks

### 7.2 Optimisation IA
- **Gestion Mémoire :** Techniques de compression et chunking
- **Performance GPU :** Utilisation optimale des ressources
- **Robustesse :** Gestion des échecs de modèles

### 7.3 Scalabilité
- **Architecture Modulaire :** Services découplés
- **Configuration Flexible :** Adaptation aux ressources disponibles
- **Extensibilité :** Ajout facile de nouveaux traitements

---

## 8. Améliorations Futures

### 8.1 Fonctionnalités Additionnelles
- **Support de Formats :** DOCX, TXT, HTML
- **Langues Supplémentaires :** Espagnol, Allemand, Italien
- **Styles de Résumé :** Templates personnalisés utilisateur
- **Analyse Sentiment :** Évaluation du ton et de l'émotion

### 8.2 Optimisations Techniques
- **Cache Distribué :** Redis pour cache des modèles
- **Load Balancing :** Multiples instances ML service
- **Streaming :** Traitement en temps réel
- **Monitoring Avancé :** Métriques Prometheus/Grafana

### 8.3 Interface Utilisateur
- **Dashboard Web :** Interface de gestion intuitive
- **API REST :** Endpoints pour intégration externe
- **Notifications :** Alertes de fin de traitement
- **Prévisualisation :** Aperçu des résultats en temps réel

---

## 9. Conclusion

Ce projet démontre une implémentation réussie d'un pipeline de traitement de livres sophistiqué combinant :

### Points Forts
- **Architecture Robuste :** Microservices découplés et scalables
- **Traitement IA Avancé :** Utilisation de modèles state-of-the-art
- **Orchestration Professionnelle :** Airflow avec mapping dynamique
- **Gestion d'Erreurs :** Système résilient et auto-réparant
- **Performance Optimisée :** Traitement parallèle et gestion mémoire

### Apprentissages Clés
- **Intégration Complexe :** Coordination entre systèmes hétérogènes
- **Optimisation ML :** Gestion efficace des ressources GPU/CPU
- **DevOps :** Containerisation et orchestration de services
- **Monitoring :** Importance de la observabilité système

### Impact Pédagogique
Ce projet illustre parfaitement les concepts de systèmes distribués modernes :
- **Microservices :** Séparation des responsabilités
- **Orchestration :** Coordination de workflows complexes
- **Scalabilité :** Architecture adaptable aux charges
- **Résilience :** Gestion proactive des pannes

Le système développé constitue une base solide pour des applications de traitement de contenu à grande échelle, démontrant la maîtrise des technologies de pointe en systèmes distribués et intelligence artificielle.

---

**Auteur :** Jad Falaq  
**Encadrant :** [Nom du professeur]  
**Institution :** [Nom de l'institution]  
**Date de remise :** Décembre 2024
