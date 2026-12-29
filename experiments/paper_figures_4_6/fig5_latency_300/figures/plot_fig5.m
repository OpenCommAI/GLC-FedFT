function fig = plot_fig5(useRaw)
%PLOT_FIG5 Reproduce the five latency curves using the supplied measurements.
%   plot_fig5         uses the exact display values from the original plot.
%   plot_fig5(true)   uses the unsmoothed means and writes Fig5_raw.*.
%   Save this file and curves.csv in the same folder.

if nargin < 1
    useRaw = false;
end
folder = fileparts(mfilename('fullpath'));
T = readtable(fullfile(folder, 'curves.csv'), 'Delimiter', ',', ...
    'VariableNamingRule', 'preserve');
iteration = T.iteration;
channels = T.channels;
assert(isequal(iteration, (1:300)') && all(channels == 128), ...
    'Expected 300 iterations with 128 test channels per iteration.');

methodNames = {'Optimal solution', 'PDD', 'DU-PDD', ...
    'TNS-Net(adapted)', 'Proposed algorithm'};
keys = {'optimum', 'pdd', 'du_pdd', 'tns_csi', 'mdu_pdd'};
raw_s = zeros(height(T), numel(keys));
display_s = raw_s;
for k = 1:numel(keys)
    raw_s(:,k) = T.(['mean128_' keys{k} '_s']);
    display_s(:,k) = T.(['mean128_' keys{k} '_display_s']);
end
assert(all(isfinite([raw_s(:); display_s(:)])), 'Missing or nonfinite data.');
save(fullfile(folder,'fig5_data.mat'), 'iteration','channels','methodNames', ...
    'raw_s','display_s','-v7');
if useRaw
    y = raw_s;
    base = fullfile(folder, 'Fig5_raw');
else
    y = display_s;
    base = fullfile(folder, 'Fig5');
end

% All font sizes are in points at the native export size.
fontName = 'Times New Roman';
tickSize = 14;
labelSize = 15.4;
legendSize = 14;
page = [444 307.5];
frame = [49.5 42 378 251.25];
rgb = [220 129 0; 235 32 36; 24 47 225; 132 43 172; 33 103 72] / 255;
lw = [1.65 1.18 1.55 0.85 1.18];

fig = figure('Name', 'Fig. 5', 'NumberTitle','off', 'Color','w', ...
    'Units', 'points', 'Position', [48 48 page], 'Renderer','painters', ...
    'InvertHardcopy','off');
set(fig, 'PaperUnits','inches', 'PaperSize',page/72, ...
    'PaperPositionMode','manual', 'PaperPosition',[0 0 page/72]);
ax = axes('Parent',fig,'Units','normalized','Position',frame./[page page], ...
    'Box','on','Layer','bottom','TickDir','in','TickLength',[0.009 0.009], ...
    'LineWidth',0.6,'Color','w','XColor',[.09 .09 .09], ...
    'YColor',[.09 .09 .09],'FontUnits','points','FontName',fontName, ...
    'FontWeight','normal','FontSize',tickSize,'TickLabelInterpreter','none', ...
    'XGrid','on','YGrid','on','GridColor',[.865 .865 .865], ...
    'GridAlpha',1,'GridLineStyle','-');
hold(ax, 'on');
h = gobjects(1,numel(keys));
for k = 1:numel(keys)
    h(k) = plot(ax,iteration,y(:,k),'Color',rgb(k,:),'LineWidth',lw(k), ...
        'DisplayName',methodNames{k},'Tag',keys{k});
end
set(h(4),'LineStyle','--','Marker','diamond','MarkerIndices',15:30:300, ...
    'MarkerSize',2.5,'MarkerEdgeColor',rgb(4,:),'MarkerFaceColor','w');
set(ax,'XLim',[1 300],'XTick',[1 50 100 150 200 250 300], ...
    'YLim',[0 20],'YTick',0:5:20);
labelArgs = {'Interpreter','none','FontName',fontName,'FontUnits','points', ...
    'FontSize',labelSize,'FontWeight','normal','Color',[0 0 0]};
xlabel(ax,'Iterations',labelArgs{:});
ylabel(ax,'Mean single-round latency (s)',labelArgs{:});
lgd = legend(ax,h,methodNames,'Location','northeast','Box','on', ...
    'FontName',fontName,'FontSize',legendSize, ...
    'FontWeight','normal','Interpreter','none','Color','w', ...
    'EdgeColor',[.12 .12 .12],'LineWidth',0.6,'AutoUpdate','off');
lgd.ItemTokenSize = [22 12];
drawnow;
lgd.Units = 'points';
pos = lgd.Position;
pos(1:2) = frame(1:2) + frame(3:4) - pos(3:4) - [12 13];
lgd.Position = pos;
lgd.Units = 'normalized';
hold(ax,'off');
drawnow;

% Save an editable figure and print two vector formats at the same page size.
savefig(fig,[base '.fig']);
print(fig,[base '.eps'],'-depsc2','-painters','-loose');
print(fig,[base '.pdf'],'-dpdf','-painters');
print(fig,[base '.png'],'-dpng','-r300');
end
