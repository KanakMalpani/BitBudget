# The exact search is CBC, checked against a small dynamic program

The exact search minimizes the sum of Unit damages under the Budget with CBC through PuLP. A dynamic program over budget steps checks it on toy problems of at most eight Units. The two answers have to match. CBC is the solver for the real model. The dynamic program exists so a wrong encoding of the constraint cannot hide behind a solver we trust.

## Considered options

- OR-Tools CP-SAT as the only solver. Also exact, and a second implementation is what makes a bug in the constraint visible.
- Trust CBC alone. Less code, and a mistaken byte constraint would still look optimal.
