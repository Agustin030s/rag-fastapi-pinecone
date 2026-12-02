"""Tests sin API keys: python -m unittest"""

import logging

# Los tests provocan errores a propósito (Pinecone caído, lote fallido, etc.):
# sus logs esperados solo ensucian la salida.
logging.disable(logging.CRITICAL)
