#!/usr/bin/env python3
"""Publie le site d'AmeliorIA avec moteur-publication. Réglages : content/site.yml ; contenus générés
depuis le dépôt : build/extension.py.

Usage : python3 site/build/build.py
"""

from pathlib import Path

from moteur_publication import publier

publier(Path(__file__).resolve().parent.parent)
