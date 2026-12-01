% Generate numerical illustrations for the LaTeX notes.
scriptDir = fileparts(mfilename('fullpath'));
addpath(scriptDir);
fprintf('MATLAB: %s\n', version);
assert(~isempty(ver('stats')), 'Statistics and Machine Learning Toolbox required.');
assert(~isempty(ver('optim')), 'Optimization Toolbox required.');
plot_svm_figures(fullfile(scriptDir, '..', '..'));
plot_chapter_figures(fullfile(scriptDir, '..', '..'));
plot_advanced_figures(fullfile(scriptDir, '..', '..'));
plot_revision_figures(fullfile(scriptDir, '..', '..'));

plot_cats_dogs_results(fullfile(scriptDir, '..', '..'));

plot_cats_dogs_verified(fullfile(scriptDir, '..', '..'));
