# Finding the key using LSTM (OPTIONAL)
This segment is optional since it requires a Dual LSTM model, we can do this question using Transformers which would be more robust, so if you wat to do this using LSTM you can take this-

In the last part we found out the size of the key, This timw we will be finding the key itself, The LSTM now learns the repetition and the subsequennt repeating patter and would try to guess the key.     
You can follow these guidelines to make the LSTM:    
(We assume that the length of the key is 5 since, if it works for 5 it will work for the smaller lengths aswell)
1. Use the same dataset, the same class to cipher the text and the same dataloader
2. choose your symbols- A-Z,' ',...etc, and make a set ,say symbols. Now pre process the data in the same fashion as done in all the previous deciphering models. 
3. Instead of dividing the set into parts of different lengths, just divide the text into many segments of 100- 150 chr each, and now make the txt ciphered.
4. divide into test and train, and one hot encode the characters in each segment, so you would get a vector of size- 100xlen(symbols),Along with this also concatenate the Actual sentence so that your output becomes - 100x(len(symbols)*2).
5. Make a LSTM model- the model is a little bit different it has one encoder and a decoder branch, dw both are
