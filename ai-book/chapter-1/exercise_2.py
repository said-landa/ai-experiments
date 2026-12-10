#Ts vs Js: automated loop

import numpy as np #does the math
import matplotlib.pyplot as plt #let's us see the letters

examples = np.array([ #code the examples manually
    [
        [ 1,  1,  1, -1],
        [-1,  1, -1, -1],
        [-1,  1, -1, -1], #T shifted left
        [-1,  1, -1, -1]
    ], 
    [
        [-1,  1,  1,  1],
        [-1, -1,  1, -1], #T shifted right
        [-1, -1,  1, -1],
        [-1, -1,  1, -1]
    ],
    [
        [-1, -1,  1, -1],
        [-1, -1,  1, -1],
        [ 1, -1,  1, -1], #J shifted left
        [ 1,  1,  1, -1]
    ],
    [
        [-1, -1, -1,  1],
        [-1, -1, -1,  1],
        [-1,  1, -1,  1], #J shifted right
        [-1,  1,  1,  1]
    ]
])

fig = plt.figure(0, (6,6)) # creates figure number 0 with a size of 6 by 6 inches--for matplotlib
for i in range(len(examples)): #loops through the 4 examples
    fig.add_subplot(2, 2, i + 1) #selects a panel in a 2-row, 2-column layout. Matplotlib numbers the panels starting at 1, so i + 1 converts the python index to the panel number.
    plt.imshow(examples[i]) #draws that example in the selected panel, turning each +1 or -1 into a coloured square.

labels = np.array([1, 1, -1, -1]) #T's should output positive values, and J's negative values.
training_inputs = np.hstack((examples.reshape(-1, 16), np.ones((len(labels), 1)))) #examples.reshape(-1, 16) puts 16 pixel values in each row. The -1 tells NumPy to infer the number of rows. We have 64 pixel values across four letters, so NumPy makes 4 rows. np.ones((len(labels), 1)) makes a column of ones. 'labels' has four labels, one per letter, so the column has shape (4, 1)--4 rows, 1 column. np.hstack((..., ...)) takes the two arrays as a tuple and joins them side by side. The column of ones becomes column 17--the bias value: Bias term is like a switch that is "always on" - it's an extra parameter that doesn't depend on our input and helps our model learn.
weights = np.zeros(17) # Initialize weights to zeros, this is equivalent to turning each knob to 12 o'clock
learningRate = 1.0

for i in range(1,10): #10 epochs/iterations--why do you think 10 is enough?
    perceptron_score = np.dot(training_inputs[i%len(labels)], weights)
    if perceptron_score <= 0 and labels[i%len(labels)] > 0:
        print(f"output is {perceptron_score} but we want it to be {labels[i%len(labels)]}, updating weights.")
        weights = weights + learningRate*training_inputs[i*len(y)]

