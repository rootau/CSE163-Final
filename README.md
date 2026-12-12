# Executive Orders and Their Impacts on Presidency

## Instalation requirements:

### Libraries:
matplotlib.pyplot\
numpy\
pandas\
pathlib\
re\
scipy\
seaborn\
tabulate

### Data:
Data of presidental approval ratings\
Data of House of Representatives affiliation\
Data of Senate affilation\
Data of executive orders



## File Descriptions:

### data_clean.py:

This file cleans our csv files and makes them into usable data. 

### summary.py:

This file gets the total amount of any group of data in the file such as any quantitative or catigorical data values. 

### test.py

This file tests our cleaned data to ensure it matches the expected formatting. 

### visualizations.py:

Creates the visualizations for our data showcasing a visual description of any data we are seeking to research and categorize. 

## How to run:


First, run data_clean.py to make sure the data is turned into a usable format for the other files. They will be created as Cleaned_[data].csv.

To get summaries of data to catagorize run summary.py, which prints the summaries of all cleaned data sets.

To get graphs and correlations run visualizations.py, which performs merges of the data, creates graphs, and creates a table of correlation values. 
