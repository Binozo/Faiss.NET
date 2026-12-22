namespace Faiss.Server.Exceptions;

public class IndexNotTrainedException()
    : Exception("The index must be trained before vectors can be added.");
