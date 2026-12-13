"""Read-only compatibility for immutable records made before the public API cleanup.

These identifiers are provenance, not current model choices. Never rewrite raw
predictions, coefficient archives, manifests or fingerprints to change a label.
"""
FINGERPRINT_SCHEMA='PDR-GU-exact-v1'
def display_log(message):
    return str(message).replace('full-spectrum GLU','full-spectrum PDR').replace('Full-spectrum GLU','Full-spectrum PDR')
