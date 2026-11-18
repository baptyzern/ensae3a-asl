# TODO - Projet ASL

Sujet : détecter les paragraphes écrits par des LLMs (humain vs IA), sur un corpus
construit par nos soins : 2 004 articles humains (BBC 2017-2021 et Le Monde
2012-2018, six thèmes) et leurs contreparties générées par 8 modèles.

## 1. Formation des groupes
- [x] Trouver un partenaire ou former un groupe de 2-3 personnes (Baptiste Yzern, Jean Lavallée)
- [x] Notifier l'enseignant via le formulaire : https://forms.gle/DKkfmxRJzkUhZqeX8
- **Deadline : 15 novembre 2026**

## 2. Choix du dataset
- [x] Identifier un dataset intéressant avec au moins 10 variables et 500 observations (corpus humain/IA, 10 à 15 variables stylométriques parmi 20, ~18 000 textes)
- [x] Comprendre le dataset et justifier la pertinence d'appliquer du machine learning
- [x] Éviter les datasets trop simples/classiques (MNIST, Iris, Boston Housing, etc.)
- [x] Source suggérée : https://archive.ics.uci.edu/ (non retenue : corpus construit)
- [ ] Notifier l'enseignant via le formulaire : https://forms.gle/nATKLErgiuZsFSm77
- **Deadline : 30 novembre 2026**

## 2 bis. Construction du corpus
- [x] Structurer le dépôt (`codes/`, `data/`, `notebooks/`, `output/`, `paper/`)
- [x] Choisir la source des textes humains et les thèmes (BBC + Le Monde, `codes/1_build_human_corpus.py`)
- [x] Télécharger et échantillonner les 2 004 textes humains
- [x] Obtenir les clés SSP Cloud et Gemini API (`.env`)
- [x] Obtenir les clés OpenAI et Anthropic (8 $ chez OpenAI, 100 $ chez Anthropic)
- [x] Choisir les modèles du serveur PSE (Ministral 3 14B Reasoning, Llama 3.1 8B)
- [x] Télécharger les deux GGUF sur le serveur PSE
- [ ] Cloner le dépôt sur le serveur PSE et y générer les textes de Ministral 3 14B et Llama 3.1 8B
- [x] Tester les 4 générateurs gratuits par API sur 2 textes par langue
- [ ] Choisir entre 10 et 15 variables parmi les 20 du README (Baptiste)
- [ ] Générer les 2 004 contreparties par modèle (fait le 18 novembre 2026 pour gemma4-26b, qwen3.6-35b, qwen3.8-27b, gemma4-31b et les deux modèles payants ; restent les deux modèles PSE)
- [ ] Contrôler le corpus : longueurs, textes rejetés, refus, doublons
- [ ] Donner au professeur l'accès au dépôt (ou le rendre public) avant le rendu, pour que le Colab puisse le cloner

## 3. Préprocessing des données
- [ ] Charger et explorer le dataset
- [ ] Analyser les statistiques descriptives
- [ ] Calculer les variables de features retenues (section FEATURES de `codes/functions.py`)
- [ ] Construire la représentation TF-IDF
- [ ] Gérer les valeurs manquantes (écart-type de longueur des phrases sur une phrase)
- [ ] Gérer les outliers si nécessaire
- [ ] Split train/test **par paragraphe** (GroupShuffleSplit, groupes = `text_id`)

## 4. Méthodes de prédiction (au moins 4)
- [ ] **Méthode interprétable** : régression logistique pénalisée sur les 20 variables
- [ ] **Méthode ensemble** : gradient boosting (ou random forest)
- [ ] **Méthode réseau de neurones** : MLP
- [ ] **Quatrième méthode** : SVM linéaire sur TF-IDF
- [ ] Justifier le choix de chaque méthode

## 5. Évaluation des modèles
- [ ] Définir les critères d'évaluation pertinents pour le problème (F1, ROC AUC)
- [ ] Implémenter l'évaluation croisée (GroupKFold)
- [ ] Comparer les performances des modèles
- [ ] Courbe F1 en fonction de la taille du set d'entraînement
- [ ] Courbe F1 en fonction du nombre de phrases (1, 2, 3, …, paragraphe entier)
- [ ] F1 par thème et par langue
- [ ] Généralisation à un générateur absent de l'entraînement (leave-one-generator-out)
- [ ] Analyser les résultats

## 6. Visualisation
- [ ] Créer des graphes esthétiques et pertinents (PDF uniquement, dans `output/figures/`)
- [ ] Chaque graphique doit être discuté dans le rapport
- [ ] Préparer des tableaux comparatifs des modèles (`output/tables/`)

## 7. Rapport (max 6 pages, PDF)
- [x] Titre + noms des auteurs (page 1)
- [x] Premier jet de l'introduction (cinq références)
- [ ] Présentation du dataset
- [ ] Justification du problème de prédiction supervisée
- [ ] Description du preprocessing
- [ ] Description des méthodes utilisées
- [ ] Résultats et discussion (graphes + tableaux)
- [ ] Conclusion
- [x] Rédaction en anglais ou français (anglais)
- [ ] Utiliser LaTeX pour les formules mathématiques
- [x] Taille de police 12, deux colonnes
- [ ] Fichier < 1 MB (images pas trop lourdes)
- [ ] **Aucun code dans le rapport**
- [x] Mentionner si le projet est réutilisé pour un autre cours (note de titre : non)
- **Deadline soumission : 23 décembre 2026**

## 8. Notebook Google Colab
- [x] Code organisé en cellules logiques (squelette `notebooks/ensae3a_asl.ipynb`)
- [ ] Cellules de texte pour expliquer chaque section
- [ ] Commentaires dans le code
- [ ] Reproduction des résultats du rapport
- **Deadline : 23 décembre 2026**

## 9. Présentation
- [ ] Préparer la présentation (10 min + 5 min Q&A)
- [ ] Choisir un créneau : https://docs.google.com/spreadsheets/d/1JxhwXhTy8V8E5jh3La5964tnL-VZyasMb3sR68JSn7E/edit?usp=sharing
- **Deadline choix du créneau : 7 décembre 2026**

---

## Dates clés récapitulatives

| Date | Échéance |
|------|----------|
| 15/11/2026 | Formation des groupes |
| 30/11/2026 | Choix du dataset |
| 07/12/2026 | Sélection créneau de présentation |
| 23/12/2026 | Soumission du rapport + Colab |
