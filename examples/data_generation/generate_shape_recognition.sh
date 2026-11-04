#!/bin/bash

# example: we can generate dotted line-drawings by using the manipulated_outlines script
uv run mindset generate manipulated_outlines \
  --canvas-size 1024 1024 \
  --outline-mode solid dotted random \
  --outline-distance 5 10 15 20 \
  --outline-scale 5 \
  --output-folder data/datasets/shape_recognition/dotted-line-drawings

# example: similarly, we can create the segmented line-drawings dataset
uv run mindset generate manipulated_outlines \
  --canvas-size 1024 1024 \
  --outline-mode solid segmented \
  --outline-distance 5 10 15 20 \
  --outline-scale 5 10 15 \
  --output-folder data/datasets/shape_recognition/segmented


# example: We can generate Navon-style outlines (i.e. outlines made of other shapes)
uv run mindset generate manipulated_outlines \
  --canvas-size 1024 1024 \
  --outline-mode asset_shape \
  --outline-asset-image African_crocodile airship armadillo banana beer_bottle bow_tie bullfrog cello coffee_mug dragonfly hammer hare ibex ice_bear jigsaw_puzzle king_penguin lawn_mower lion llama lynx paintbrush peacock pretzel revolver running_shoe sewing_machine snail space_shuttle standard_poodle sulphur_butterfly teapot tiger toucan trombone white_wolf zebra \
  --outline-distance 10 \
  --outline-scale 10 15 20 25 \
  --output-folder data/datasets/shape_recognition/navon-outlines


# example: similarly, we can create textured datasets
uv run mindset generate manipulated_textures \
  --canvas-size 1024 1024 \
  --texture-mode flat lines grid checkerboard dots \
  --texture-spacing 5 10 15 \
  --texture-scale 3 \
  --output-folder data/datasets/shape_recognition/textured


# example: or a Navon condition as well.
uv run mindset generate manipulated_textures \
  --canvas-size 1024 1024 \
  --texture-mode asset_shape \
  --texture-asset-image African_crocodile airship armadillo banana beer_bottle bow_tie bullfrog cello coffee_mug dragonfly hammer hare ibex ice_bear jigsaw_puzzle king_penguin lawn_mower lion llama lynx paintbrush peacock pretzel revolver running_shoe sewing_machine snail space_shuttle standard_poodle sulphur_butterfly teapot tiger toucan trombone white_wolf zebra \
  --texture-spacing 30 \
  --texture-scale 15 20 25 \
  --output-folder data/datasets/shape_recognition/navon-shapes


# example: or compose textures by manipulating lines that determine foreground and background
uv run mindset generate composite_textures \
  --canvas-size 1024 1024 \
  --fg-texture-mode lines \
  --bg-texture-mode lines \
  --fg-texture-angle 0 15 30 45 60 75 90 \
  --bg-texture-angle 0 15 30 45 60 75 90  \
  --output-folder data/datasets/shape_recognition/composite-lines


# example: or using different letters
uv run mindset generate composite_textures \
  --canvas-size 1024 1024 \
  --fg-texture-mode letters \
  --bg-texture-mode letters \
  --fg-texture-text Q T W A \
  --bg-texture-text O I V V \
  --fg-texture-scale 15 \
  --bg-texture-scale 15 \
  --fg-texture-angle 0 \
  --bg-texture-angle 0 \
  --output-folder data/datasets/shape_recognition/composite-letters
