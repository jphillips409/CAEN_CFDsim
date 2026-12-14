# CAEN_CFDsim
To simulate the behavior of the CAEN digital CFD algorithm when used on fast signals from radiation detectors.

Written by Johnathan Phillips on 12/10/2026
Email: j.s.phillips@wustl.edu

Purpose:

	To simulate the effects of digitization granularity on the constant fraction discriminator timestamp of a digitized signal.

Necessary packages:

	sys
	pathlib
	numpy
	scipy
	PySide6
	pyqtgraph

Running the code:

	When the code is executed it will bring up a GUI that lets you change the:
		CFD fraction
		CFD delay
		Digitizer sampling time
		Coarseness of the samples along "real time"
		Pulse shape (WIP)

	There are three graphs:

		1 (left). A visualization of what a CFD does to a signal. The code will be able to accept + or - signals eventually

		2 (top right). The "real" timestamp for a signal vs the CFD timestamp from the CAEN algorithm (zero-crossing linear interpolation). The diagonal line shows the result of a perfect CFD timestamp.

		3 (bottom right). The ideal timestamp ("perfect" CFD) minus the CAEN algorithm timestamp.

	One can zoom in/out and move the graphs, and clicking "Reset Views" will snap back to the default views.

	If you want to use a different pulse shape, you can load it from a .txt file using "Load Shape File".

	The real vs CFD curve can also be exported as a spline using "Save Spline Knots".

Loading pulse shapes:

	By default this code uses the signal from a plastic scintillator attached to a phototube. This was fitted to a gaussian convolved with an error function.

	In an ideal world, i.e., one where I had more time, this code would accept any analytic pulse shape. That is not close to being implemented.

	If you want to modify the code for a different shape it should be pretty easy, and the anaylitic function, gaus convolved with error, can probably accomodate pulses from several different detectors.
