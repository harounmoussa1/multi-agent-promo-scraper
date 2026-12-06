"""Format des données extraites : modèle Product, conversion des prix et motif des prix affichés."""
import re
from typing import Optional

from pydantic import BaseModel, Field, field_validator

# Prix du type "$1,099.99", "£51.77", "12,50 €" ou "1 169,000 DT"
# (espace simple entre les chiffres, jamais de retour à la ligne)
_NUM = r"\d{1,3}(?:[ ,.]\d{3})+(?:[.,]\d{1,3})?|\d+(?:[.,]\d{1,3})?"
_CUR = r"(?:€|\$|£|DT|TND|DA|DZD|MAD|DH|EUR|USD|GBP|CHF|FCFA|XOF)(?![A-Za-z])"
PRICE_RE = re.compile(rf"[$€£] ?(?:{_NUM})|(?:{_NUM}) ?{_CUR}")


def _to_number(value):
    """Accepte 1099.99, "1099.99", "$1,099.99", "4 étoiles"... et renvoie un nombre."""
    if value is None or isinstance(value, (int, float)):
        return value
    text = str(value)
    match = re.search(r"\d[\d\s,.]*", text)
    if not match:
        return None
    num = re.sub(r"\s", "", match.group()).rstrip(".,")
    if "," in num and "." in num:      # 1,099.99 (US) ou 1.099,99 (Europe)
        dec, thousands = (",", ".") if num.rfind(",") > num.rfind(".") else (".", ",")
        num = num.replace(thousands, "").replace(dec, ".")
    elif "," in num:
        head, _, tail = num.rpartition(",")
        # "1,099" en dollars = mille ; "169,000 DT" ou "12,50 €" = virgule décimale
        european = re.search(r"€|\b(DT|TND|DA|DZD|MAD|DH|EUR|CHF|FCFA|XOF)\b", text)
        if num.count(",") > 1 or (len(tail) == 3 and len(head) <= 3 and not european):
            num = num.replace(",", "")
        else:
            num = head.replace(",", "") + "." + tail
    try:
        return float(num)
    except ValueError:
        return None


class Product(BaseModel):
    """Un produit trouvé sur un site e-commerce."""

    name: str = Field(description="Nom complet du produit")
    price: Optional[float] = Field(None, description="Prix sous forme de nombre, ex: 295.99")
    currency: Optional[str] = Field(None, description="Devise, ex: USD, EUR, GBP")
    rating: Optional[float] = Field(None, description="Note (ex: nombre d'étoiles sur 5)")
    reviews_count: Optional[int] = Field(None, description="Nombre d'avis clients")
    category: Optional[str] = Field(None, description="Catégorie, ex: Laptops")
    description: Optional[str] = Field(None, description="Description courte")
    availability: Optional[str] = Field(None, description="Disponibilité, ex: In stock")
    url: Optional[str] = Field(None, description="URL de la page du produit")

    # Llama renvoie parfois les nombres sous forme de texte : on les convertit
    @field_validator("price", "rating", mode="before")
    @classmethod
    def parse_float(cls, v):
        return _to_number(v)

    @field_validator("reviews_count", mode="before")
    @classmethod
    def parse_int(cls, v):
        n = _to_number(v)
        return int(n) if n is not None else None


# Schéma JSON d'un produit dans les réponses du LLM (format « function calling » OpenAI/Groq)
PRODUCT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Nom complet du produit"},
        "price": {"type": "number", "description": "Prix en nombre, ex: 295.99"},
        "currency": {"type": "string", "description": "Devise, ex: USD, EUR, TND"},
        "rating": {"type": "number", "description": "Note sur 5"},
        "reviews_count": {"type": "integer", "description": "Nombre d'avis"},
        "category": {"type": "string"},
        "description": {"type": "string"},
        "availability": {"type": "string"},
        "url": {"type": "string", "description": "URL de la page du produit (le lien [nom](url))"},
    },
    "required": ["name", "price", "url"],
}
