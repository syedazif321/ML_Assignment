# What I did

I started by going through the CSV to understand what was in it. There are 311 slides from 309 patients, labelled ADENO (207) or SQUAMOUS (104). Early on I noticed that the Diagnosis column already names the subtype, so using it would basically give the model the answer. I left it out.

Next I did some EDA. The IHC markers turned out to be the strongest signal: p40 is almost always positive in squamous cases and TTF1 in adeno cases. Sex also showed some link to the subtype, but age didn't. A lot of marker results were missing, and the classes are roughly 2:1, so I went with balanced accuracy as the main metric and used class weights.

For preprocessing I split Age/Sex into two columns and grouped the messy site descriptions into a few categories (site, side and lobe). I kept TTF1, Napsin A and p40, and treated a missing marker as "not tested" instead of negative. CK7 and CK20 had too few values to be useful. While cross-checking the marker columns against the IHC text, I found and fixed 25 values on 9 slides and logged every change. I didn't delete any rows or change any labels.

I split the data into train (200), validation (50) and test (61), keeping each patient in only one split. I didn't touch the test set until the very end.

Then I compared seven models using 5-fold cross-validation. SVM and Logistic Regression did best, and the tree models were overfitting. I tuned the top four, and after tuning they all ended up close (around 0.81 to 0.82). I picked Logistic Regression because it was simple, stable and good at catching squamous cases, and kept Random Forest as a backup.

On the test set Logistic Regression got a balanced accuracy of 0.776, with squamous recall of 0.952 and ROC-AUC of 0.865. The interesting part was that it got 29 of 30 right when markers were available, but only 15 of 31 when they weren't.

Finally I wrapped the model in a FastAPI app with input validation and a warning for predictions without markers, and deployed it on Render's free tier: https://lung-cancer-api-jo47.onrender.com/docs

Things I'd still like to do: try an MLP, and test the model on data from another source.
