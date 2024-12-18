function exportWorkspaceToJSON(filename)
    % exportWorkspaceToJSON - Exports current workspace variables to a JSON file.
    %
    % Syntax: exportWorkspaceToJSON(filename)
    %
    % Inputs:
    %   filename - Name of the JSON file to export (e.g., 'workspace.json').
    %
    % Example usage:
    %   exportWorkspaceToJSON('workspace.json');
    
    if nargin < 1
        error('Filename must be specified.');
    end
    
    % Get the current workspace variables
    vars = evalin('base', 'whos');
    workspaceStruct = struct();
    
    % Convert each variable to a field in the struct
    for i = 1:length(vars)
        varName = vars(i).name;
        varValue = evalin('base', varName);
        
        % Check if the variable is a function handle
        if isa(varValue, 'function_handle')
            % Convert function handle to string
            continue;
            %workspaceStruct.(varName) = func2str(varValue);
        elseif issparse(varValue)
            workspaceStruct.(varName) = full(varValue);
        else
            % Directly store other variable types
            workspaceStruct.(varName) = varValue;
        end
        
    end
    
    % Encode struct to JSON
    jsonData = jsonencode(workspaceStruct);
    
    % Pretty-print the JSON (optional, for readability)
    jsonData = strrep(jsonData, ',', sprintf(',\n'));
    jsonData = strrep(jsonData, '{', sprintf('{\n'));
    jsonData = strrep(jsonData, '}', sprintf('\n}'));
    
    % Write to file
    fileID = fopen(filename, 'w');
    if fileID == -1
        error('Cannot open file %s for writing.', filename);
    end
    fprintf(fileID, '%s', jsonData);
    fclose(fileID);
    
    fprintf('Workspace exported to %s successfully.\n', filename);
end


