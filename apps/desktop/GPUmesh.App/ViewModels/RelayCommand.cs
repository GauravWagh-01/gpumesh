using System.Windows.Input;

namespace GPUmesh.App.ViewModels;

/// <summary>
/// Synchronous <see cref="ICommand"/> implementation for MVVM UI bindings.
/// </summary>
public sealed class RelayCommand : ICommand
{
    private readonly Action _execute;
    private readonly Func<bool>? _canExecute;

    public RelayCommand(Action execute, Func<bool>? canExecute = null)
    {
        ArgumentNullException.ThrowIfNull(execute);
        _execute = execute;
        _canExecute = canExecute;
    }

    public event EventHandler? CanExecuteChanged;

    public bool CanExecute(object? parameter) => _canExecute?.Invoke() ?? true;

    public void Execute(object? parameter)
    {
        if (CanExecute(parameter))
        {
            _execute();
        }
    }

    public void RaiseCanExecuteChanged() => CanExecuteChanged?.Invoke(this, EventArgs.Empty);
}

/// <summary>
/// Asynchronous <see cref="ICommand"/> implementation supporting re-entrancy guards and awaitable test execution.
/// </summary>
public sealed class AsyncRelayCommand : ICommand
{
    private readonly Func<Task> _execute;
    private readonly Func<bool>? _canExecute;
    private readonly Action<Exception>? _onError;
    private int _isExecuting;

    public AsyncRelayCommand(
        Func<Task> execute,
        Func<bool>? canExecute = null,
        Action<Exception>? onError = null)
    {
        ArgumentNullException.ThrowIfNull(execute);
        _execute = execute;
        _canExecute = canExecute;
        _onError = onError;
    }

    public bool IsExecuting => Volatile.Read(ref _isExecuting) != 0;

    public event EventHandler? CanExecuteChanged;

    public bool CanExecute(object? parameter) =>
        !IsExecuting && (_canExecute?.Invoke() ?? true);

    public async void Execute(object? parameter)
    {
        try
        {
            await ExecuteAsync().ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _onError?.Invoke(ex);
        }
    }

    public async Task ExecuteAsync()
    {
        if (!(_canExecute?.Invoke() ?? true))
        {
            return;
        }

        if (Interlocked.Exchange(ref _isExecuting, 1) != 0)
        {
            return;
        }

        var syncContext = SynchronizationContext.Current;
        RaiseCanExecuteChanged(syncContext);
        try
        {
            await _execute().ConfigureAwait(false);
        }
        finally
        {
            Volatile.Write(ref _isExecuting, 0);
            RaiseCanExecuteChanged(syncContext);
        }
    }

    public void RaiseCanExecuteChanged() => RaiseCanExecuteChanged(SynchronizationContext.Current);

    private void RaiseCanExecuteChanged(SynchronizationContext? syncContext)
    {
        var handler = CanExecuteChanged;
        if (handler is null)
        {
            return;
        }

        if (syncContext is not null && !ReferenceEquals(syncContext, SynchronizationContext.Current))
        {
            syncContext.Post(_ => CanExecuteChanged?.Invoke(this, EventArgs.Empty), null);
        }
        else
        {
            handler.Invoke(this, EventArgs.Empty);
        }
    }
}
