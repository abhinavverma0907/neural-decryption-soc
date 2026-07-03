# Vigenere Cipher

Vigenere cipher is a polyalphabetic cipher, unlike the monoalphabetic ones- substitution and ceiser (where the alphabet was mapped to a single alphabet- one to one function), but in vigenere cipher we do one to many mapping.
A key is used to create such one to many mapping, and main objective is to figureout the key while deciphering it.      

Vigenere cipher details:    
https://www.geeksforgeeks.org/dsa/vigenere-cipher/

# Deciphering Vigenere Cipher 
To decipher the vigenere cipher we need to find the key, but the key might be anything any word- hence for simplicity we assume the key might have a length less than or equal to 5, since the avg word length in English is 4.7 (approx. 5).
and then we have to find what the word is after deciphering its length. So for this we need to make two models- one, which can predict the len of the word, second, the word itself.

# Part 1
Making a model to find out the length of the Key

How to make it?
1. Make your dataset by importing text from any book, use this code to get one:         

import nltk        
nltk.download('gutenberg')        
from nltk.corpus import gutenberg               
text_net = (        
    gutenberg.raw('austen-emma.txt')+gutenberg.raw('austen-persuasion.txt')             
).lower()  

2. Choose your symbols set like done in ceiser cipher, all lower english letters +' '+
