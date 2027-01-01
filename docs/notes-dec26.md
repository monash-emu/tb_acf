- Scope - we don't even need to mention the health system aspects here, because they are now clearly out of scope of this project which is just about natural history (I think this is a hangover from when we were going to include calibration to prevalence surveys and ACF interventions as the last stage of analysis)
<!-- - On further issue with extrapulmonary disease - If we just use the calibrated focus diffusion parameter to transfer people from extrapulmonary into the pulmonary rows, I'm worried that this will happen too infrequently (if the focus diffusion parameter is almost zero) - perhaps we should just have a separate parameter for transitions between the extrapulmonary and pulmonary compartments -->
<!-- - The current landscape we have defined is quite complicated and I'm worried that people won't read our results as a practical recipe for constructing their own TB models. To address this, can we include a 2x2 pulmonary configuration as a special case of our current landscape? I don't really see any issues with this, but can you please confirm? I guess we would want to provide parameters for each of the eight (four compartment pairs by two direction) transitions rather than characterising our parameters as diffusion and drift. -->
- Typo "programme" instead of "program"
- There was one other typo, which I've lost now
- Spaces before `^2` in 9.2 table
- Not completely sure about the notation in `active-tb-landscape.md`. Rather than having `Pe` for the Peclet number across a full dimension of the landscape, why not call this `Pe_x` or `Pe_y`. We're currently using `Pe_n`, `Pe_y` and `Pe` - so having both `Pe` and `Pe_y` seems somewhat redundant.
- Ordering of document
- "Focus has no natural units" - is this still true, or can we say that fixing the threshold at 0.5 is what gives the units?
- Need to read through Section 4 again
- ?Flesh out description of healing formula
- Make read more like a supplement
- "The parameters mean the same thing at every m and n" - I guess this is not strictly true now because of the entry to the top row
- 13.3, infectiousness - we can remove this - it's not really relevant to the landscape stage