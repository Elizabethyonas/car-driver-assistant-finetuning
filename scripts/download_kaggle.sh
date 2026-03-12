#!/bin/bash

mkdir -p data/raw

kaggle datasets download -d jahaidulislam/car-specification-dataset-1945-2020 -p data/raw --unzip
kaggle datasets download -d nehalbirla/vehicle-dataset-from-cardekho -p data/raw --unzip
kaggle datasets download -d ebrahimhaquebhatti/75000-used-cars-dataset-with-specifications -p data/raw --unzip