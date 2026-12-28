
- use the sdnext style of storing/looking for models with directories per model type and possible subdirectories.
- use a specific output directory, configurable in config.yml and the WebUI, default to ~/Pictures/stable-diffusion.rs/
- use automatic naming for output files with the scheme <number>-<ISO date>-<modelname>.jpg. If there are previous files use the highest <number> and increment it for the next file.
- Besides the sampler add a selection box for an Upscale model to the WebUI. 
- Add a list of active LORAs and a LORA model picker to the WebUI together with a float entry for the model strength (default: 1.0)

- Look at the stable-diffusion.cpp code and implement missing features / model types. 
