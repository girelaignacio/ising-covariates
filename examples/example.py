### Import libraries ###
import numpy as np
import pandas as pd
from sufficientMRF import IsingModel

### Multidimensional Poverty Measurement ###

# Define dimensions and indicators in dictionary
dimensions_indicators = {
    "hl" : ["d_cm","d_nutr"],
    "ed" : ["d_satt","d_educ"],
    "ls" : ["d_elct","d_wtr","d_sani","d_hsg","d_ckfl","d_asst"]
}

def calculate_weights(mpi_indicators):
    """
    Parameters:
    mpi_indicators: dictionary
    Computation of each dimension and indicators weigths following capability approach criterion

    Returns two dictionaries: one with dimensions weigths and another with indicators weights
    """
    dim_weights  = {}
    indic_weights = {}
    for key in mpi_indicators.keys():
        weight = 1/len(mpi_indicators.keys())
        dim_weights[key] = weight
        for value in mpi_indicators[key]:
            indic_weights[value] = weight / len(mpi_indicators[key])
            
    return dim_weights, indic_weights

def deprivation_score(mpi_indicators,data):
    dimensions_weights, indicators_weights = calculate_weights(mpi_indicators)
    indicators_ = list(indicators_weights.keys())
    mpi_data = data[indicators_]
    #mpi_data = mpi_data.to_numpy()
    for indicator in mpi_data.columns:
        mpi_data[indicator] *= indicators_weights[indicator]
    score = mpi_data.sum(axis=1)
    
    return score

def censored_deprivation_score(deprivation_score, k):
    censored_deprivation_score = np.where(deprivation_score >= k, deprivation_score, 0)
    
    return censored_deprivation_score


df = pd.read_csv('./examples/caf_mics18-19', index_col=0)
# clean data
df = df.dropna()
df = df.astype(int)
# calculate censored deprivation scores
c_k = censored_deprivation_score(deprivation_score(dimensions_indicators, df), 33/100)

# Prepare data
mpi_poor =  np.where(c_k > 0, 1, 0).reshape(-1,1)
data = df
data['Y'] = mpi_poor

model = IsingModel(n_jobs = -1)

model.fit(X=data.drop('Y', axis=1), y=data['Y'])


print("Estimated parameters:")
print(model._coefs_conserv)