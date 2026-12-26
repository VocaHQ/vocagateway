"""Text to speech: its own models and lifecycle, separate from transcription.

The gateway selects one transcription engine at a time, and people want to use
both directions, so a voice model is never an entry in that selection.
"""
